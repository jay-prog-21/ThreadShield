
from pathlib import Path

import numpy as np
from PIL import Image


LEGACY_FEATURE_COUNT = 71
STANDARD_FEATURE_COUNT = 203
SPATIAL_FEATURE_COUNT = 218

def extract_legacy_features(image_path, frame_index=0):
    """
    Extract the original 71 statistical and pixel-level features.
    Matches training/train_image_detector_v1.py.
    """

    pixels, _ = _load_grayscale(image_path, frame_index)

    features = []

    # 5 basic pixel statistics
    features.extend([
        pixels.mean(),
        pixels.std(),
        np.median(pixels),
        np.percentile(pixels, 25),
        np.percentile(pixels, 75)
    ])

    # 32-bin pixel intensity histogram
    histogram, _ = np.histogram(
        pixels, bins=32, range=(0, 256), density=True
    )
    features.extend(histogram)

    # 8 bit-plane statistics
    for bit in range(8):
        plane = (pixels >> bit) & 1
        features.append(plane.mean())

    # 2 LSB transition statistics
    lsb = pixels & 1

    horizontal = lsb[:, 1:] != lsb[:, :-1]
    vertical = lsb[1:, :] != lsb[:-1, :]

    features.extend([
        horizontal.mean(),
        vertical.mean()
    ])

    # 24 neighboring-pixel difference features
    for difference in [
        np.abs(
            pixels[:, 1:].astype(np.int16) -
            pixels[:, :-1].astype(np.int16)
        ),
        np.abs(
            pixels[1:, :].astype(np.int16) -
            pixels[:-1, :].astype(np.int16)
        )
    ]:
        features.extend([
            difference.mean(),
            difference.std()
        ])

        diff_hist, _ = np.histogram(
            difference,
            bins=[0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 256],
            density=True
        )
        features.extend(diff_hist)

    result = np.asarray(features, dtype=np.float32)

    if result.size != LEGACY_FEATURE_COUNT:
        raise ValueError(
            f"Expected {LEGACY_FEATURE_COUNT} features, "
            f"got {result.size}"
        )

    if not np.all(np.isfinite(result)):
        raise ValueError("Feature extraction produced invalid values.")

    return result



def _load_grayscale(image_path, frame_index=0):
    """
    Read an image frame without re-encoding the original file.
    Grayscale conversion happens in memory for feature extraction.
    """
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
        pixels = np.asarray(
            image.convert("L"),
            dtype=np.uint8
        ).copy()

        image_format = image.format

    if pixels.ndim != 2:
        raise ValueError("Could not create a grayscale image.")

    height, width = pixels.shape

    if height < 2 or width < 2:
        raise ValueError(
            "Image must be at least 2x2 pixels."
        )

    return pixels, image_format


def extract_standard_features(image_path, frame_index=0):
    """
    Extract the verified 203 statistical and LSB features.
    Matches training/train_image_detector.py.
    """
    pixels, _ = _load_grayscale(image_path, frame_index)

    features = []

    # 1. Basic pixel statistics
    features.extend([
        pixels.mean(),
        pixels.std(),
        np.median(pixels),
        np.percentile(pixels, 25),
        np.percentile(pixels, 75)
    ])

    # 2. Pixel intensity histogram
    histogram, _ = np.histogram(
        pixels,
        bins=32,
        range=(0, 256),
        density=True
    )
    features.extend(histogram)

    # 3. Bit-plane statistics
    for bit in range(8):
        plane = (pixels >> bit) & 1
        features.append(plane.mean())

    # 4. LSB transition statistics
    lsb = pixels & 1

    horizontal = lsb[:, 1:] != lsb[:, :-1]
    vertical = lsb[1:, :] != lsb[:-1, :]

    features.extend([
        horizontal.mean(),
        vertical.mean()
    ])

    # 5. Neighbouring pixel differences
    differences = [
        np.abs(
            pixels[:, 1:].astype(np.int16)
            - pixels[:, :-1].astype(np.int16)
        ),
        np.abs(
            pixels[1:, :].astype(np.int16)
            - pixels[:-1, :].astype(np.int16)
        )
    ]

    for difference in differences:
        features.extend([
            difference.mean(),
            difference.std()
        ])

        diff_hist, _ = np.histogram(
            difference,
            bins=[0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 256],
            density=True
        )
        features.extend(diff_hist)

    # 6. Adjacent even/odd intensity pair imbalance
    intensity_counts = np.bincount(
        pixels.ravel(),
        minlength=256
    )

    even_counts = intensity_counts[0::2].astype(np.float64)
    odd_counts = intensity_counts[1::2].astype(np.float64)

    pair_imbalance = (
        np.abs(even_counts - odd_counts)
        / (even_counts + odd_counts + 1e-8)
    )

    features.extend(pair_imbalance)

    # 7. Overall pair-balance statistics
    features.extend([
        pair_imbalance.mean(),
        pair_imbalance.std(),
        np.median(pair_imbalance),
        np.percentile(pair_imbalance, 75)
    ])

    result = np.asarray(features, dtype=np.float32)

    if result.size != STANDARD_FEATURE_COUNT:
        raise RuntimeError(
            f"Expected {STANDARD_FEATURE_COUNT} features, "
            f"got {result.size}."
        )

    if not np.isfinite(result).all():
        raise ValueError("Feature extraction produced invalid values.")

    return result


def extract_spatial_features(image_path, frame_index=0):
    """
    Extract the verified 218 statistical and spatial LSB features.
    Matches training/train_image_detector_spatial.py.
    """
    pixels, _ = _load_grayscale(image_path, frame_index)

    features = []

    # 1. Basic pixel statistics
    features.extend([
        pixels.mean(),
        pixels.std(),
        np.median(pixels),
        np.percentile(pixels, 25),
        np.percentile(pixels, 75)
    ])

    # 2. Pixel intensity histogram
    histogram, _ = np.histogram(
        pixels,
        bins=32,
        range=(0, 256),
        density=True
    )
    features.extend(histogram)

    # 3. Bit-plane statistics
    for bit in range(8):
        plane = (pixels >> bit) & 1
        features.append(plane.mean())

    # 4. LSB transition statistics
    lsb = pixels & 1

    horizontal = lsb[:, 1:] != lsb[:, :-1]
    vertical = lsb[1:, :] != lsb[:-1, :]

    features.extend([
        horizontal.mean(),
        vertical.mean()
    ])

    # 5. Neighbouring pixel differences
    differences = [
        np.abs(
            pixels[:, 1:].astype(np.int16)
            - pixels[:, :-1].astype(np.int16)
        ),
        np.abs(
            pixels[1:, :].astype(np.int16)
            - pixels[:-1, :].astype(np.int16)
        )
    ]

    for difference in differences:
        features.extend([
            difference.mean(),
            difference.std()
        ])

        diff_hist, _ = np.histogram(
            difference,
            bins=[0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 256],
            density=True
        )
        features.extend(diff_hist)

    # 6. Adjacent even/odd intensity pair imbalance
    intensity_counts = np.bincount(
        pixels.ravel(),
        minlength=256
    )

    even_counts = intensity_counts[0::2].astype(np.float64)
    odd_counts = intensity_counts[1::2].astype(np.float64)

    pair_imbalance = (
        np.abs(even_counts - odd_counts)
        / (even_counts + odd_counts + 1e-8)
    )

    features.extend(pair_imbalance)

    # 7. Overall pair-balance statistics
    features.extend([
        pair_imbalance.mean(),
        pair_imbalance.std(),
        np.median(pair_imbalance),
        np.percentile(pair_imbalance, 75)
    ])

    # 8. Local LSB spatial features (8x8 grid)
    grid_size = 8
    height, width = lsb.shape

    block_h = height // grid_size
    block_w = width // grid_size

    if block_h < 2 or block_w < 2:
        raise ValueError(
            "Spatial extraction requires an image of at least "
            "16x16 pixels."
        )

    local_proportions = []
    local_horizontal = []
    local_vertical = []

    for row in range(grid_size):
        for col in range(grid_size):
            block = lsb[
                row * block_h:(row + 1) * block_h,
                col * block_w:(col + 1) * block_w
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
        local_vertical
    ):
        features.extend([
            np.mean(values),
            np.std(values),
            np.min(values),
            np.max(values),
            np.percentile(values, 25)
        ])

    result = np.asarray(features, dtype=np.float32)

    if result.size != SPATIAL_FEATURE_COUNT:
        raise RuntimeError(
            f"Expected {SPATIAL_FEATURE_COUNT} features, "
            f"got {result.size}."
        )

    if not np.isfinite(result).all():
        raise ValueError("Feature extraction produced invalid values.")

    return result

