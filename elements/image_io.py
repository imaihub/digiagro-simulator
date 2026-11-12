import glob
import os

import cv2
import imagecodecs
import numpy as np
from PIL import Image

# File types an image-folder dataset can contain (matched case-insensitively).
# They're decoded with `load_image_numpy`.
DATASET_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".jxl", ".avif")


def is_dataset_image(path: str) -> bool:
    """Whether `path` is an image a dataset folder uses (generated minimaps excluded)."""
    name = os.path.basename(path).lower()
    return name.endswith(DATASET_IMAGE_EXTENSIONS) and "minimap" not in name


def list_dataset_images(folder: str) -> list[str]:
    """
    The image files of an image-folder dataset, sorted.

    Images in the folder's immediate subdirectories are used when there are
    any; otherwise the images directly in the folder.
    """
    if not folder or not os.path.isdir(folder):
        return []

    files = []
    for entry in sorted(os.listdir(folder)):
        entry_path = os.path.join(folder, entry)
        if os.path.isdir(entry_path):
            files.extend(glob.glob(os.path.join(glob.escape(entry_path), "*")))

    files = [f for f in files if os.path.isfile(f) and is_dataset_image(f)]
    if not files:
        files = [f for f in glob.glob(os.path.join(glob.escape(folder), "*")) if os.path.isfile(f) and is_dataset_image(f)]

    return sorted(files)


def decode_image(buffer: bytes, to_rgb: bool = True) -> np.ndarray:
    """
    Decode image from buffer to np.ndarray and its width and height.

    :param buffer: Buffer with image data
    :param to_rgb: Convert from BGR to RGB automatically

    :return: Decoded image, width, height
    """
    image_array = np.frombuffer(buffer, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if to_rgb:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def encode_image(image: np.ndarray, image_quality: int = 90) -> bytes:
    """
    Encode image to bytes to the data can be sent to a server.

    :param image: Np.ndarray with image data
    :param image_quality: Quality of encoded image

    :return: Bytes of encoded image
    """
    encoded, buffer = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_BGR2RGB), [int(cv2.IMWRITE_JPEG_QUALITY), image_quality])

    return buffer.tobytes()


def load_image_numpy(path: str) -> np.ndarray:
    """
    Load an image file as an RGB `uint8` array (H x W x 3).

    Greyscale images get three channels, alpha is dropped and 16-bit images
    are scaled to 8 bits, so every dataset tile has the same layout.

    :param path: Path of the image
    :return: The image
    """
    if path.lower().endswith(".avif"):
        # Pillow converts 10/12-bit AVIF to 8-bit colour correctly; imagecodecs
        # would return the raw 10/12-bit values in a uint16 array.
        with Image.open(path) as pil_image:
            return np.asarray(pil_image.convert("RGB"))

    image = imagecodecs.imread(path)
    if image.ndim == 2:  # Greyscale.
        image = np.stack([image] * 3, axis=-1)
    image = image[..., :3]
    if image.dtype == np.uint16:  # 16-bit PNG.
        image = (image >> 8).astype(np.uint8)
    return np.ascontiguousarray(image)
