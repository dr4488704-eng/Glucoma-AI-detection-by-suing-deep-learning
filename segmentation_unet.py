"""
GlaucoScan AI — Optic Disc/Cup Segmentation (U-Net)
=========================================================
A binary classification ("glaucoma"/"normal") label alone isn't how
ophthalmology actually reasons about this. The primary quantitative
biomarker is the Cup-to-Disc Ratio (CDR) — how much of the optic disc is
occupied by the cup. CDR > 0.6-0.65 is a standard referral threshold.

This module trains a U-Net to segment the optic disc and cup (two output
channels), then computes CDR geometrically from the predicted masks. The
DRISHTI-GS dataset's *SoftMap files (ODsegSoftmap / cupsegSoftmap, seen
in the original dataset folders) are exactly the ground-truth masks
needed for this — the original project downloaded that data but never
used the segmentation labels, only the binary glaucoma/normal folders.

Why this is a meaningfully "more advanced" addition, not just more code:
it turns the tool from "black box says glaucoma/normal" into "here is
the measured CDR, here is the segmented region, here is the standard
clinical threshold it's being compared against" — auditable by an
ophthalmologist against numbers they already trust.
"""

import numpy as np


def conv_block(x, filters):
    from tensorflow.keras import layers
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return x


def build_unet(img_size=256, n_channels=3, n_classes=2):
    """n_classes=2 -> [disc_mask, cup_mask], each a separate sigmoid
    output channel (multi-label, not mutually exclusive — the cup is a
    subregion inside the disc, not a separate class)."""
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(img_size, img_size, n_channels))

    # Encoder
    c1 = conv_block(inputs, 32); p1 = layers.MaxPooling2D()(c1)
    c2 = conv_block(p1, 64);     p2 = layers.MaxPooling2D()(c2)
    c3 = conv_block(p2, 128);    p3 = layers.MaxPooling2D()(c3)
    c4 = conv_block(p3, 256);    p4 = layers.MaxPooling2D()(c4)

    # Bottleneck
    bn = conv_block(p4, 512)

    # Decoder
    u4 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(bn)
    u4 = layers.Concatenate()([u4, c4]); c5 = conv_block(u4, 256)

    u3 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c5)
    u3 = layers.Concatenate()([u3, c3]); c6 = conv_block(u3, 128)

    u2 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c6)
    u2 = layers.Concatenate()([u2, c2]); c7 = conv_block(u2, 64)

    u1 = layers.Conv2DTranspose(32, 2, strides=2, padding="same")(c7)
    u1 = layers.Concatenate()([u1, c1]); c8 = conv_block(u1, 32)

    outputs = layers.Conv2D(n_classes, 1, activation="sigmoid", name="masks")(c8)

    return models.Model(inputs, outputs, name="glaucoscan_unet")


def dice_loss(y_true, y_pred, smooth=1.0):
    import tensorflow as tf
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1 - (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def combined_loss(y_true, y_pred):
    """BCE + Dice. BCE alone tends to under-segment small structures like
    the cup (a small minority of pixels); Dice directly optimizes overlap
    and is far less sensitive to the disc/cup class imbalance at the
    pixel level."""
    import tensorflow as tf
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + dice_loss(y_true, y_pred)


def dice_coefficient(y_true, y_pred, smooth=1.0):
    import tensorflow as tf
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred > 0.5, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def compute_cdr(disc_mask, cup_mask, method="area"):
    """Computes Cup-to-Disc Ratio from binary masks.
      method="area": sqrt(cup_area / disc_area) — the standard
        area-based CDR used clinically (area ratio, then sqrt to express
        as a linear/diameter-equivalent ratio).
      method="vertical": vertical-diameter ratio (max column span),
        closer to what an ophthalmologist eyeballs on a fundus photo.
    Returns None if disc_mask has no positive pixels (segmentation failed
    or disc not visible) rather than raising or returning a bogus 0.0 —
    callers must handle this explicitly.
    """
    disc_area = np.sum(disc_mask > 0.5)
    cup_area = np.sum(cup_mask > 0.5)
    if disc_area == 0:
        return None

    if method == "area":
        return float(np.sqrt(cup_area / disc_area))

    elif method == "vertical":
        disc_rows = np.where(np.any(disc_mask > 0.5, axis=1))[0]
        cup_rows = np.where(np.any(cup_mask > 0.5, axis=1))[0]
        if len(disc_rows) == 0:
            return None
        disc_extent = disc_rows.max() - disc_rows.min() + 1
        cup_extent = (cup_rows.max() - cup_rows.min() + 1) if len(cup_rows) else 0
        return float(cup_extent / disc_extent)

    raise ValueError(f"Unknown method: {method}")


CDR_REFERRAL_THRESHOLD = 0.6  # standard clinical cutoff; asymmetry between
                                # eyes (>0.2 difference) is an additional
                                # independent red flag not computed here
                                # since it needs both-eye image pairing.


def interpret_cdr(cdr):
    if cdr is None:
        return "Segmentation failed — disc not detected. Do not report a CDR value."
    if cdr >= CDR_REFERRAL_THRESHOLD:
        return f"CDR {cdr:.2f} — above standard referral threshold ({CDR_REFERRAL_THRESHOLD}). Recommend ophthalmology referral."
    return f"CDR {cdr:.2f} — within typical normal range (threshold {CDR_REFERRAL_THRESHOLD})."


if __name__ == "__main__":
    model = build_unet()
    model.summary()
