"""Loading image files into Qt, including formats Qt can't read itself."""

from PyQt6.QtGui import QImage, QPixmap

from elements.image_io import load_image_numpy


def load_pixmap(path: str) -> QPixmap:
    """
    Load `path` as a QPixmap.

    Qt reads the common formats itself. AVIF and JPEG XL (dataset images) are
    decoded the way the Dataset Provider decodes them. Returns a null pixmap
    when the file can't be read.
    """
    pixmap = QPixmap(path)
    if not pixmap.isNull():
        return pixmap

    try:
        image = load_image_numpy(path)
    except Exception:
        return QPixmap()

    height, width, _ = image.shape
    qt_image = QImage(image.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qt_image.copy())  # copy(): don't keep pointing at `image`.
