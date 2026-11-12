from PyQt6.QtWidgets import QApplication

# Icon/logo sizes throughout the GUI are authored against this reference
# resolution. `scaled_px` maps them onto the actual primary screen so they
# take up a proportionate amount of space on smaller displays instead of a
# fixed pixel count that can dominate a small/low-res screen.
_REFERENCE_WIDTH = 1920
_REFERENCE_HEIGHT = 1080
_MIN_SCALE = 0.5
_MAX_SCALE = 1.25


def ui_scale() -> float:
    """
    Return the scale factor for reference-resolution pixel sizes on this screen.

    Computed from the primary screen's available geometry relative to the
    1920x1080 reference resolution the GUI's icon/logo sizes were designed
    for, clamped to a sane range so very large or very small screens don't
    produce unusable icon sizes.

    :return: Multiplier to apply to a reference-resolution pixel size.
    """
    screen = QApplication.primaryScreen()
    if screen is None:
        return 1.0

    geometry = screen.availableGeometry()
    if geometry.width() <= 0 or geometry.height() <= 0:
        return 1.0

    width_scale = geometry.width() / _REFERENCE_WIDTH
    height_scale = geometry.height() / _REFERENCE_HEIGHT

    return max(_MIN_SCALE, min(_MAX_SCALE, width_scale, height_scale))


def scaled_px(reference_px: int) -> int:
    """
    Scale a pixel size authored against the 1920x1080 reference resolution to
    the current primary screen.

    :param reference_px: Size in pixels at the 1920x1080 reference resolution.
    :return: Scaled size in pixels, at least 1.
    """
    return max(1, round(reference_px * ui_scale()))

def scaled_pt(reference_pt: float, minimum_pt: float = 9.0) -> float:
    """
    Scale a font size authored against the 1920x1080 reference resolution to
    the current primary screen.

    Point sizes already grow with the OS display scaling, so without this a
    font sized for a desktop monitor takes up far more of a small laptop
    screen, forcing a lot of scrolling.

    :param reference_pt: Font size in points at the 1920x1080 reference resolution.
    :param minimum_pt: Smallest size to return, to keep text readable.
    :return: Scaled font size in points.
    """
    return max(minimum_pt, reference_pt * ui_scale())
