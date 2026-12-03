"""
GlaucoScan AI — DICOM Support
===================================
Real ophthalmology imaging pipelines (Zeiss, Topcon, Heidelberg fundus
cameras/OCT) export in DICOM format (Ophthalmic Photography IOD), not
JPEG/PNG. This module reads DICOM fundus images, extracts the clinically
relevant fields, converts to the RGB array format the model expects, and
optionally anonymizes patient-identifying tags before any image leaves
a clinical environment for inference (critical for HIPAA/GDPR
compliance if this is ever used with real patient data — this project's
DRISHTI-GS/ACRIMA/RIM-ONE training data is de-identified research data,
but production input from an actual clinic will not be, by default).
"""

import io
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import pydicom
    from pydicom.dataset import Dataset
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False


# Tags that must be stripped or replaced before an image can leave a
# clinical network — this list follows the DICOM PS3.15 Basic
# Application Level Confidentiality Profile, trimmed to the tags most
# relevant for ophthalmic photography. NOT a complete de-identification
# implementation — use a validated tool (e.g. RSNA CTP, DicomAnonymizer)
# for anything touching real patient data; this is a starting point.
PHI_TAGS_TO_STRIP = [
    "PatientName", "PatientID", "PatientBirthDate", "PatientAddress",
    "PatientTelephoneNumbers", "OtherPatientIDs", "OtherPatientNames",
    "ReferringPhysicianName", "InstitutionName", "InstitutionAddress",
    "StationName", "OperatorsName", "AccessionNumber",
]


@dataclass
class DicomFundusImage:
    pixel_array: np.ndarray            # RGB, uint8, ready for model preprocessing
    laterality: Optional[str]          # "R" or "L" eye, if present in the file
    modality: Optional[str]
    manufacturer: Optional[str]
    rows: int
    columns: int
    was_anonymized: bool


def _require_pydicom():
    if not HAS_PYDICOM:
        raise ImportError(
            "pydicom is required for DICOM support. Install with: pip install pydicom"
        )


def read_dicom_fundus(file_bytes_or_path, anonymize=True) -> DicomFundusImage:
    """Reads a DICOM file (path or bytes) and returns a DicomFundusImage
    with an RGB pixel array ready for the standard preprocessing
    pipeline. Handles both single-frame and the (less common) multi-frame
    case by taking the first frame."""
    _require_pydicom()

    if isinstance(file_bytes_or_path, (bytes, bytearray)):
        ds = pydicom.dcmread(io.BytesIO(file_bytes_or_path))
    else:
        ds = pydicom.dcmread(file_bytes_or_path)

    pixel_array = ds.pixel_array

    # Multi-frame: take first frame
    if pixel_array.ndim == 4:
        pixel_array = pixel_array[0]

    # Grayscale -> 3-channel (fundus cameras are normally RGB, but some
    # OCT-adjacent exports can be single-channel)
    if pixel_array.ndim == 2:
        pixel_array = np.stack([pixel_array] * 3, axis=-1)

    # Photometric interpretation: DICOM color images are sometimes
    # YBR_FULL_422 rather than RGB — pydicom's pixel_array does NOT
    # auto-convert this in older versions, so check explicitly.
    photometric = getattr(ds, "PhotometricInterpretation", "RGB")
    if "YBR" in photometric:
        pixel_array = pydicom.pixel_data_handlers.util.convert_color_space(
            pixel_array, photometric, "RGB"
        )

    # Normalize to uint8 if the source is higher bit-depth
    if pixel_array.dtype != np.uint8:
        pixel_array = _normalize_to_uint8(pixel_array)

    laterality = getattr(ds, "ImageLaterality", None) or getattr(ds, "Laterality", None)
    modality = getattr(ds, "Modality", None)
    manufacturer = getattr(ds, "Manufacturer", None)

    was_anonymized = False
    if anonymize:
        _anonymize_in_place(ds)
        was_anonymized = True

    return DicomFundusImage(
        pixel_array=pixel_array,
        laterality=laterality,
        modality=modality,
        manufacturer=manufacturer,
        rows=int(ds.Rows),
        columns=int(ds.Columns),
        was_anonymized=was_anonymized,
    )


def _normalize_to_uint8(arr):
    arr = arr.astype("float32")
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max - arr_min < 1e-6:
        return np.zeros_like(arr, dtype="uint8")
    normalized = (arr - arr_min) / (arr_max - arr_min) * 255.0
    return normalized.astype("uint8")


def _anonymize_in_place(ds: "Dataset"):
    """Strips the PHI tag list defined above. This mutates the tags on
    the in-memory dataset only — the pixel array already extracted is
    unaffected. Does NOT strip burned-in annotations in the pixel data
    itself (some fundus camera exports burn patient info directly into
    the image) — check ds.BurnedInAnnotation if present and reject/flag
    those files for manual review rather than trusting this function
    alone."""
    for tag_name in PHI_TAGS_TO_STRIP:
        if hasattr(ds, tag_name):
            setattr(ds, tag_name, "ANONYMIZED")

    burned_in = getattr(ds, "BurnedInAnnotation", None)
    if burned_in == "YES":
        import warnings
        warnings.warn(
            "DICOM file has BurnedInAnnotation=YES — patient info may be "
            "burned into the pixel data itself. Tag stripping alone does "
            "NOT remove this. Flag for manual review before use."
        )


if __name__ == "__main__":
    import argparse

    from PIL import Image

    p = argparse.ArgumentParser()
    p.add_argument("--dicom_path", required=True)
    p.add_argument("--output_png", default="./converted.png")
    p.add_argument("--no_anonymize", action="store_true")
    args = p.parse_args()

    result = read_dicom_fundus(args.dicom_path, anonymize=not args.no_anonymize)
    Image.fromarray(result.pixel_array).save(args.output_png)
    print(f"Converted: {result.rows}x{result.columns}, laterality={result.laterality}, "
          f"modality={result.modality}, manufacturer={result.manufacturer}, "
          f"anonymized={result.was_anonymized}")
    print(f"Saved to {args.output_png}")
