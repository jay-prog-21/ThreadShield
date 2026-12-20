
from pathlib import Path
from PIL import Image
import numpy as np

SOURCE = Path("datasets/BOSSbase_1.01")
OUTPUT = Path("datasets/lsb_test")

NORMAL = OUTPUT / "normal"
STEGO = OUTPUT / "steganography"

TEST_COUNT = 10
SEED = 42

MESSAGE = "THREADSHIELD_TEST_MESSAGE"


def embed_lsb(image, message, seed):
    """Embed a binary message into selected LSB pixel positions."""

    pixels = np.array(image, dtype=np.uint8)
    flat = pixels.flatten().copy()

    # Convert message into bits and add an end marker.
    message_bytes = message.encode("utf-8") + b"\x00"
    message_bits = np.unpackbits(
        np.frombuffer(message_bytes, dtype=np.uint8)
    )

    if len(message_bits) > flat.size:
        raise ValueError("Message is too large for this image.")

    # Choose reproducible pixel positions.
    rng = np.random.default_rng(seed)
    positions = rng.permutation(flat.size)[:len(message_bits)]

    # Change only the selected pixel LSBs.
    flat[positions] = (
        (flat[positions] & 254) | message_bits
    )

    modified = flat.reshape(pixels.shape)

    return Image.fromarray(modified)


def main():
    NORMAL.mkdir(parents=True, exist_ok=True)
    STEGO.mkdir(parents=True, exist_ok=True)

    files = sorted(
        SOURCE.glob("*.pgm"),
        key=lambda p: int(p.stem)
    )

    if len(files) < TEST_COUNT:
        raise RuntimeError("Not enough source images.")

    for index, source in enumerate(files[:TEST_COUNT]):

        with Image.open(source) as image:
            image = image.convert("L")

            # Save original image as PNG.
            normal_path = NORMAL / f"{source.stem}.png"
            image.save(normal_path, format="PNG")

            # Generate matching steganographic image.
            stego_image = embed_lsb(
                image,
                MESSAGE,
                SEED + index
            )

            stego_path = STEGO / f"{source.stem}.png"
            stego_image.save(stego_path, format="PNG")

        print(f"Processed {source.name}")

    print("\nMessage-based dataset preparation complete!")
    print(f"Normal images: {len(list(NORMAL.glob('*.png')))}")
    print(f"Stego images: {len(list(STEGO.glob('*.png')))}")
    print(f"Embedded message: {MESSAGE}")


if __name__ == "__main__":
    main()
