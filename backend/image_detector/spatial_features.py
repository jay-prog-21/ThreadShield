from pathlib import Path

import numpy as np
from PIL import Image


SPATIAL_FEATURE_COUNT = 218


def _load_grayscale(image_path, frame_index=0):
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    with Image.open(path) as image:
        frame_count = getattr(image, "n_frames", 1)

        if frame_index < 0 or frame_index >= frame_count:
            raise ValueError(
                f"Invalid frame index {frame_index}. "
                f"Image contains {frame_count} frame(s)."
            )

        image.seek(frame_index)
        pixels = np.asarray(image.convert("L"), dtype=np.uint8)
        image_format = image.format

    if pixels.ndim != 2:
        raise ValueError("Could not create a grayscale image.")

    height, width = pixels.shape

    if height < 2 or width < 2:
        raise ValueError("Image must be at least 2x2 pixels.")

    return pixels, image_format


def extract_spatial_features(image_path, frame_index=0):
    """Extract the training-compatible 218 statistical and spatial LSB features."""
    pixels, _ = _load_grayscale(image_path, frame_index)

    features = []

    percentiles = np.percentile(pixels, (25, 50, 75))
    features.extend([
        pixels.mean(),
        pixels.std(),
        percentiles[1],
        percentiles[0],
        percentiles[2],
    ])

    histogram, _ = np.histogram(
        pixels,
        bins=32,
        range=(0, 256),
        density=True,
    )
    features.extend(histogram)

    plane = np.empty_like(pixels)
    for bit in range(8):
        np.right_shift(pixels, bit, out=plane)
        np.bitwise_and(plane, 1, out=plane)
        features.append(plane.mean())

    np.bitwise_and(pixels, 1, out=plane)
    lsb = plane

    features.extend([
        (lsb[:, 1:] != lsb[:, :-1]).mean(),
        (lsb[1:, :] != lsb[:-1, :]).mean(),
    ])

    for left, right in (
        (pixels[:, 1:], pixels[:, :-1]),
        (pixels[1:, :], pixels[:-1, :]),
    ):
        difference = left.astype(np.int16)
        difference -= right
        np.abs(difference, out=difference)

        features.extend([
            difference.mean(),
            difference.std(),
        ])

        diff_hist, _ = np.histogram(
            difference,
            bins=[0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 256],
            density=True,
        )
        features.extend(diff_hist)
        del difference

    intensity_counts = np.bincount(pixels.ravel(), minlength=256)
    even_counts = intensity_counts[0::2].astype(np.float64)
    odd_counts = intensity_counts[1::2].astype(np.float64)
    pair_imbalance = (
        np.abs(even_counts - odd_counts)
        / (even_counts + odd_counts + 1e-8)
    )
    features.extend(pair_imbalance)

    features.extend([
        pair_imbalance.mean(),
        pair_imbalance.std(),
        np.median(pair_imbalance),
        np.percentile(pair_imbalance, 75),
    ])

    grid_size = 8
    height, width = lsb.shape
    block_h = height // grid_size
    block_w = width // grid_size

    if block_h < 2 or block_w < 2:
        raise ValueError(
            "Spatial extraction requires an image of at least 16x16 pixels."
        )

    local_proportions = []
    local_horizontal = []
    local_vertical = []

    for row in range(grid_size):
        for col in range(grid_size):
            block = lsb[
                row * block_h:(row + 1) * block_h,
                col * block_w:(col + 1) * block_w,
            ]
            local_proportions.append(block.mean())
            local_horizontal.append(
                (block[:, 1:] != block[:, :-1]).mean()
            )
            local_vertical.append(
                (block[1:, :] != block[:-1, :]).mean()
            )

    for values in (
        local_proportions,
        local_horizontal,
        local_vertical,
    ):
        features.extend([
            np.mean(values),
            np.std(values),
            np.min(values),
            np.max(values),
            np.percentile(values, 25),
        ])

    result = np.asarray(features, dtype=np.float32)

    if result.size != SPATIAL_FEATURE_COUNT:
        raise RuntimeError(
            f"Expected {SPATIAL_FEATURE_COUNT} features, got {result.size}."
        )

    if not np.isfinite(result).all():
        raise ValueError("Feature extraction produced invalid values.")

    return result
