from pathlib import Path

import numpy as np
from PIL import Image

from engine.feature_extractors import extract_spatial_features


ADVANCED_FEATURE_COUNT = 431

RESIDUAL_BINS = [
    -256, -16, -8, -4, -2, -1, 0,
    1, 2, 4, 8, 16, 256
]


def _transition_rate(array, axis):
    if axis == 1:
        return np.mean(array[:, 1:] != array[:, :-1])
    if axis == 0:
        return np.mean(array[1:, :] != array[:-1, :])
    raise ValueError("Unsupported axis")


def _residual_features(pixels):
    features = []

    differences = [
        pixels[:, 1:].astype(np.int16)
        - pixels[:, :-1].astype(np.int16),

        pixels[1:, :].astype(np.int16)
        - pixels[:-1, :].astype(np.int16),

        pixels[1:, 1:].astype(np.int16)
        - pixels[:-1, :-1].astype(np.int16),
    ]

    for difference in differences:
        absolute = np.abs(difference)

        features.extend([
            difference.mean(),
            difference.std(),
            absolute.mean(),
            absolute.std(),
        ])

        histogram, _ = np.histogram(
            difference,
            bins=RESIDUAL_BINS,
        )

        histogram = histogram.astype(np.float64)
        histogram /= max(histogram.sum(), 1)

        features.extend(histogram)

    return features


def _rgb_features(rgb):
    features = []

    for channel_index in range(3):
        channel = rgb[:, :, channel_index]
        lsb = channel & 1

        features.extend([
            lsb.mean(),
            _transition_rate(lsb, 1),
            _transition_rate(lsb, 0),
            np.mean(lsb[1:, 1:] != lsb[:-1, :-1]),
            ((channel >> 1) & 1).mean(),
            np.abs(
                channel[:, 1:].astype(np.int16)
                - channel[:, :-1].astype(np.int16)
            ).mean(),
            np.abs(
                channel[1:, :].astype(np.int16)
                - channel[:-1, :].astype(np.int16)
            ).mean(),
        ])

    return features


def _local_lsb_features(pixels):
    lsb = pixels & 1

    height, width = lsb.shape
    grid_size = 4

    block_h = height // grid_size
    block_w = width // grid_size

    if block_h < 2 or block_w < 2:
        raise ValueError("Image must be at least 8x8 pixels.")

    features = []

    for row in range(grid_size):
        for col in range(grid_size):
            block = lsb[
                row * block_h:(row + 1) * block_h,
                col * block_w:(col + 1) * block_w,
            ]

            features.extend([
                block.mean(),
                _transition_rate(block, 1),
                _transition_rate(block, 0),
            ])

    return features


def extract_advanced_features(image_path, frame_index=0):
    """
    Advanced 335-feature pipeline.

    Combines the verified 218 spatial features with:
    - 21 RGB features
    - 48 signed residual features
    - 48 local LSB features\n    - 48 residual co-occurrence features\n    - 48 local texture features
    """

    path = Path(image_path)

    base_features = extract_spatial_features(
        path, frame_index
    )

    with Image.open(path) as image:
        if frame_index < 0 or frame_index >= getattr(image, "n_frames", 1):
            raise ValueError("Invalid frame index.")

        image.seek(frame_index)
        rgb = np.asarray(
            image.convert("RGB"),
            dtype=np.uint8,
        ).copy()

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Could not decode RGB image.")

    if rgb.shape[0] < 8 or rgb.shape[1] < 8:
        raise ValueError("Image must be at least 8x8 pixels.")

    grayscale = np.asarray(
        Image.fromarray(rgb).convert("L"),
        dtype=np.uint8,
    )

    additional = (
        _rgb_features(rgb)
        + _residual_features(grayscale)
        + _local_lsb_features(grayscale)
        + _cooccurrence_features(grayscale)
        + _texture_features(grayscale)
    )

    result = np.concatenate([
        base_features,
        np.asarray(additional, dtype=np.float32),
    ])

    if result.size != ADVANCED_FEATURE_COUNT:
        raise RuntimeError(
            f"Expected {ADVANCED_FEATURE_COUNT} features, "
            f"got {result.size}"
        )

    if not np.isfinite(result).all():
        raise ValueError("Advanced features contain invalid values.")

    return result.astype(np.float32)


def _cooccurrence_features(pixels):
    """48 higher-order residual co-occurrence features."""
    gray = pixels.astype(np.int16)

    residuals = [
        gray[:, 1:] - gray[:, :-1],
        gray[1:, :] - gray[:-1, :],
        gray[1:, 1:] - gray[:-1, :-1],
    ]

    features = []
    edges = np.array([-256, -4, -2, -1, 0, 1, 2, 4, 256])

    for residual in residuals:
        quantized = np.digitize(residual, edges[1:-1])
        left = quantized[:, :-1].ravel()
        right = quantized[:, 1:].ravel()

        joint = np.zeros((8, 8), dtype=np.float64)
        np.add.at(joint, (left, right), 1)
        joint /= max(joint.sum(), 1.0)

        p = joint.ravel()
        nonzero = p[p > 0]

        row_sum = joint.sum(axis=1)
        col_sum = joint.sum(axis=0)
        diagonal = np.trace(joint)
        adjacent = sum(
            joint[i, j]
            for i in range(8)
            for j in range(8)
            if abs(i - j) == 1
        )

        features.extend([
            -np.sum(nonzero * np.log2(nonzero)),
            p.max(),
            p.min(),
            np.sum(p ** 2),
            np.std(p),
            np.mean(np.abs(joint - joint.T)),
            diagonal,
            adjacent,
            row_sum.mean(),
            row_sum.std(),
            col_sum.mean(),
            col_sum.std(),
            -np.sum(row_sum[row_sum > 0] * np.log2(row_sum[row_sum > 0])),
            -np.sum(col_sum[col_sum > 0] * np.log2(col_sum[col_sum > 0])),
            np.sum(np.abs(np.diff(row_sum))),
            np.sum(np.abs(np.diff(col_sum))),
        ])

    return features


def _texture_features(pixels):
    """48 local texture features from a 4x4 image grid."""
    height, width = pixels.shape
    features = []

    for row in range(4):
        for col in range(4):
            y0 = row * height // 4
            y1 = (row + 1) * height // 4
            x0 = col * width // 4
            x1 = (col + 1) * width // 4

            block = pixels[y0:y1, x0:x1]

            if block.size == 0:
                raise ValueError("Image too small for texture extraction.")

            values = block.ravel()
            histogram = np.bincount(values, minlength=256).astype(np.float64)
            probabilities = histogram / histogram.sum()
            probabilities = probabilities[probabilities > 0]

            entropy = -np.sum(
                probabilities * np.log2(probabilities)
            )

            horizontal = np.abs(
                block[:, 1:].astype(np.int16)
                - block[:, :-1].astype(np.int16)
            )

            vertical = np.abs(
                block[1:, :].astype(np.int16)
                - block[:-1, :].astype(np.int16)
            )

            features.extend([
                block.std(),
                entropy,
                (horizontal.mean() + vertical.mean()) / 2,
            ])

    return features
