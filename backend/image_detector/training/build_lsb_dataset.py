
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
import numpy as np
import csv

SOURCE = Path("datasets/BOSSbase_1.01")
OUTPUT = Path("datasets/lsb_dataset_0.1bpp")

PAYLOAD_RATE = 0.1
SEED = 42


def embed_binary_payload(image, seed):
    """Embed a reproducible random binary payload using LSB replacement."""

    pixels = np.array(image, dtype=np.uint8)
    flat = pixels.flatten().copy()

    bit_count = int(flat.size * PAYLOAD_RATE)

    rng = np.random.default_rng(seed)

    # Generate actual binary payload bytes.
    byte_count = (bit_count + 7) // 8
    payload_bytes = rng.integers(
        0, 256, size=byte_count, dtype=np.uint8
    )

    payload_bits = np.unpackbits(payload_bytes)[:bit_count]

    # Select unique pixel positions reproducibly.
    positions = rng.choice(
        flat.size, size=bit_count, replace=False
    )

    # Modify only selected least significant bits.
    flat[positions] = (
        (flat[positions] & 254) | payload_bits
    )

    return flat.reshape(pixels.shape), bit_count


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Rename or remove it before rebuilding."
        )

    files = sorted(
        SOURCE.glob("*.pgm"),
        key=lambda p: int(p.stem)
    )

    if len(files) != 10000:
        raise RuntimeError(
            f"Expected 10000 images, found {len(files)}"
        )

    # Split source images BEFORE creating their stego versions.
    train_files, remaining = train_test_split(
        files, test_size=0.30, random_state=SEED
    )

    validation_files, test_files = train_test_split(
        remaining, test_size=0.50, random_state=SEED
    )

    splits = {
        "train": train_files,
        "validation": validation_files,
        "test": test_files
    }

    metadata = []

    for split_name, split_files in splits.items():
        normal_dir = OUTPUT / split_name / "normal"
        stego_dir = OUTPUT / split_name / "steganography"

        normal_dir.mkdir(parents=True)
        stego_dir.mkdir(parents=True)

        print(f"\nPreparing {split_name}: {len(split_files)} pairs")

        for source in split_files:
            image_id = int(source.stem)
            image_seed = SEED + image_id

            with Image.open(source) as image:
                image = image.convert("L")

                original = np.array(image, dtype=np.uint8)

                modified, bit_count = embed_binary_payload(
                    image, image_seed
                )

                filename = f"{source.stem}.png"

                image.save(
                    normal_dir / filename,
                    format="PNG"
                )

                Image.fromarray(modified).save(
                    stego_dir / filename,
                    format="PNG"
                )

            metadata.append({
                "image_id": image_id,
                "split": split_name,
                "seed": image_seed,
                "payload_bits": bit_count,
                "payload_rate_bpp": PAYLOAD_RATE
            })

        print(f"Completed {split_name}")

    # Save a record of the source-image splits and payload settings.
    with open(OUTPUT / "metadata.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image_id",
                "split",
                "seed",
                "payload_bits",
                "payload_rate_bpp"
            ]
        )
        writer.writeheader()
        writer.writerows(metadata)

    print("\nDATASET GENERATION COMPLETE")

    for split_name, split_files in splits.items():
        print(f"{split_name}: {len(split_files)} normal + "
              f"{len(split_files)} stego")

    print(f"Dataset location: {OUTPUT}")


if __name__ == "__main__":
    main()

