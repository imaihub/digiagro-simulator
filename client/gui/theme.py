"""
DigiAgro application theme.

The base theme is always the DigiAgro brand: the two greens from the logo
(`BRAND_FOREST` and `BRAND_LIME`) plus white, and a handful of tints derived
from them. Those carry every accent in the GUI -- buttons, focus rings,
selections, sliders, progress bars, tabs, table headers and the sidebar.

The `dark`/`light` choice only picks the neutral colors around them (window,
input and panel backgrounds, text, borders), each with a slight green cast so
they sit well next to the brand colors.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import pyqtgraph as pg
from PyQt6.QtCore import QByteArray, Qt
from PyQt6.QtGui import QColor, QIcon, QPalette, QPixmap
from PyQt6.QtWidgets import QApplication

# Sampled from resources/DigiAgro_logo.webp.
BRAND_FOREST = "#0E6838"
BRAND_LIME = "#8DC045"
BRAND_WHITE = "#FFFFFF"

# Tints derived from the two brand greens.
FOREST_DEEP = "#094A27"
FOREST_BRIGHT = "#15834A"
LIME_SOFT = "#B7DD84"
LIME_DEEP = "#6B9E2B"
FERN = "#3E9A48"  # halfway between forest and lime


@dataclass(frozen=True)
class Theme:
    """Resolved colors for one theme variant. Every value is a CSS hex color."""

    name: str

    # Neutrals: picked by the dark/light variant.
    window: str
    surface: str
    base: str
    alt_base: str
    border: str
    text: str
    text_muted: str
    placeholder: str
    disabled_bg: str
    disabled_text: str

    # Brand-derived accents, tuned per variant for contrast.
    accent: str
    accent_text: str
    group_title: str
    link: str
    viewport: str

    # Brand colors, identical in both variants.
    button: str = BRAND_FOREST
    button_hover: str = FOREST_BRIGHT
    button_pressed: str = FOREST_DEEP
    button_text: str = BRAND_WHITE
    sidebar_top: str = BRAND_FOREST
    sidebar_bottom: str = FOREST_DEEP
    sidebar_icon: str = BRAND_WHITE

    # PID graph curves.
    plot_p: str = BRAND_LIME
    plot_i: str = "#38B2C4"
    plot_d: str = "#F0A43A"


DARK = Theme(
    name="dark",
    window="#121814",
    surface="#1B241F",
    base="#0F1512",
    alt_base="#1E2923",
    border="#2F4036",
    text="#E6EFE8",
    text_muted="#A9BBAE",
    placeholder="#8FA596",
    disabled_bg="#26302A",
    disabled_text="#6C7C71",
    accent=BRAND_LIME,
    accent_text="#0F1512",
    group_title=LIME_SOFT,
    link=LIME_SOFT,
    viewport="#0A0F0C",
)

LIGHT = Theme(
    name="light",
    window="#E9F0E4",
    surface=BRAND_WHITE,
    base="#F5F9F1",
    alt_base="#EEF4E8",
    border="#D0DDC7",
    text="#17271D",
    text_muted="#4E6255",
    placeholder="#6A7D6F",
    disabled_bg="#E1E8DC",
    disabled_text="#95A399",
    accent=BRAND_FOREST,
    accent_text=BRAND_WHITE,
    group_title=BRAND_FOREST,
    link=FOREST_BRIGHT,
    viewport="#15231A",
)

THEMES: dict[str, Theme] = {DARK.name: DARK, LIGHT.name: LIGHT}

_current_theme: Theme = DARK


def current_theme() -> Theme:
    """Return the theme last applied with `apply_theme`."""
    return _current_theme


def apply_theme(app: QApplication, name: str) -> Theme:
    """
    Apply the DigiAgro theme in its `dark` or `light` variant to `app`.

    Sets the Fusion style, a matching `QPalette`, the application stylesheet
    and pyqtgraph's default colors. Must run before any `pg.PlotWidget` is
    created, since pyqtgraph only reads its config at construction time.

    :param app: Qt application instance.
    :param name: Variant name, `dark` or `light`.
    :return: The applied theme.
    """
    global _current_theme

    theme = THEMES[name]
    _current_theme = theme

    app.setStyle("Fusion")
    app.setPalette(_build_palette(theme))
    app.setStyleSheet(_build_stylesheet(theme))

    pg.setConfigOptions(background=theme.base, foreground=theme.text_muted, antialias=True)

    return theme


def tinted_icon(svg_path: str, color: str) -> QIcon:
    """
    Load a single-color SVG icon and recolor all of its fills to `color`.

    The bundled icons are drawn in near-black, which disappears on the green
    sidebar; recoloring keeps them readable on any background.
    """
    with open(svg_path, "r", encoding="utf-8") as file:
        svg = file.read()

    svg = svg.replace('fill="#231F20"', f'fill="{color}"')

    pixmap = QPixmap()
    pixmap.loadFromData(QByteArray(svg.encode("utf-8")), "SVG")
    return QIcon(pixmap)


def _build_palette(theme: Theme) -> QPalette:
    """Build the `QPalette` for widgets the stylesheet doesn't fully cover."""
    palette = QPalette()
    role = QPalette.ColorRole

    colors = {
        role.Window: theme.window,
        role.WindowText: theme.text,
        role.Base: theme.base,
        role.AlternateBase: theme.alt_base,
        role.ToolTipBase: theme.surface,
        role.ToolTipText: theme.text,
        role.PlaceholderText: theme.placeholder,
        role.Text: theme.text,
        role.Button: theme.surface,
        role.ButtonText: theme.text,
        role.BrightText: BRAND_WHITE,
        role.Highlight: theme.accent,
        role.HighlightedText: theme.accent_text,
        role.Link: theme.link,
        role.LinkVisited: theme.link,
        role.Light: theme.alt_base,
        role.Midlight: theme.border,
        role.Mid: theme.border,
        role.Dark: theme.border,
        role.Shadow: theme.base,
    }
    for color_role, color in colors.items():
        palette.setColor(color_role, QColor(color))

    disabled = QPalette.ColorGroup.Disabled
    for color_role in (role.WindowText, role.Text, role.ButtonText, role.PlaceholderText):
        palette.setColor(disabled, color_role, QColor(theme.disabled_text))
    palette.setColor(disabled, role.Button, QColor(theme.disabled_bg))
    palette.setColor(disabled, role.Base, QColor(theme.disabled_bg))

    # Keep selections visibly branded when the window loses focus.
    palette.setColor(QPalette.ColorGroup.Inactive, role.Highlight, QColor(theme.accent))
    palette.setColor(QPalette.ColorGroup.Inactive, role.HighlightedText, QColor(theme.accent_text))

    return palette


def _write_stylesheet_icons(t: Theme) -> dict[str, str]:
    """
    Write the small SVGs the stylesheet references (arrows, checkmark)
    in theme `t`'s colors, and return their paths keyed by name.

    Stylesheets can only load images from files or Qt resources, and these
    need per-theme colors, so they're generated into a temp directory.
    """
    icon_dir = Path(tempfile.gettempdir()) / "digiagro_theme"
    icon_dir.mkdir(exist_ok=True)

    arrow_up = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M1 7 L5 2.5 L9 7" fill="none" stroke="{}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    arrow = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M1 3 L5 7.5 L9 3" fill="none" stroke="{}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    check = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 12"><path d="M2.5 6.2 L5 8.7 L9.7 3.5" fill="none" stroke="{}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'

    svgs = {
        "arrow": arrow.format(t.accent),
        "arrow_disabled": arrow.format(t.disabled_text),
        "arrow_up": arrow_up.format(t.accent),
        "arrow_on_button": arrow.format(t.button_text),
        "check": check.format(FOREST_DEEP),
    }

    paths = {}
    for name, svg in svgs.items():
        path = icon_dir / f"{t.name}_{name}.svg"
        path.write_text(svg, encoding="utf-8")
        paths[name] = path.as_posix()

    return paths


def _build_stylesheet(t: Theme) -> str:
    """Build the application-wide stylesheet for theme `t`."""
    icons = _write_stylesheet_icons(t)

    return f"""
QToolTip {{
    background-color: {t.surface};
    color: {t.text};
    border: 1px solid {t.accent};
    border-radius: 4px;
    padding: 4px 6px;
}}

/* ---------- Sidebar: brand band ---------- */
QWidget#Sidebar {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {t.sidebar_top}, stop:1 {t.sidebar_bottom});
    border-radius: 10px;
}}
QLabel#SidebarLogoCard {{
    background-color: {BRAND_WHITE};
    border-radius: 8px;
    padding: 6px;
}}
QPushButton#SidebarButton {{
    background-color: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 8px;
    padding: 0px;
}}
QPushButton#SidebarButton:hover {{
    background-color: rgba(255, 255, 255, 28);
}}
QPushButton#SidebarButton:checked {{
    background-color: rgba(141, 192, 69, 70);
    border-left: 3px solid {BRAND_LIME};
}}

/* ---------- Cards ----------
   Group boxes are borderless cards set off from the window by their
   background alone. Flat group boxes (`setFlat(True)`, used for untitled
   grouping inside a card) and scroll areas are transparent, so there are
   never boxes inside boxes. Qt can't match an empty `[title=""]`, hence
   the flat property. */
QGroupBox {{
    background-color: {t.surface};
    border: none;
    border-radius: 8px;
    margin-top: 0px;
    padding-top: 1.7em;
}}
QGroupBox::title {{
    subcontrol-origin: padding;
    subcontrol-position: top left;
    left: 10px;
    top: 7px;
    padding: 0px;
    color: {t.group_title};
    font-weight: bold;
}}
QGroupBox QGroupBox {{
    background-color: {t.alt_base};
    border-radius: 6px;
}}
QGroupBox[flat="true"] {{
    background-color: transparent;
    border-radius: 0px;
    padding-top: 0px;
}}
QScrollArea {{
    background-color: transparent;
    border: none;
}}
QScrollArea > QWidget#qt_scrollarea_viewport,
QScrollArea > QWidget#qt_scrollarea_viewport > QWidget {{
    /* setWidget() turns on autoFillBackground for the content widget,
       which would paint the window color over the card. */
    background-color: transparent;
}}

QLabel#SectionHeader {{
    color: {t.group_title};
    font-weight: bold;
    padding-top: 6px;
}}

QFrame#Separator {{
    border: none;
    background-color: {t.border};
    max-height: 1px;
    min-height: 1px;
    margin: 5px 0px;
}}

/* ---------- Buttons ---------- */
QPushButton {{
    background-color: {t.button};
    color: {t.button_text};
    border: 1px solid {t.button_pressed};
    border-radius: 5px;
    padding: 2px 10px;
}}
QPushButton:hover {{
    background-color: {t.button_hover};
    border-color: {BRAND_LIME};
}}
QPushButton:pressed {{
    background-color: {t.button_pressed};
}}
QPushButton:checked {{
    background-color: {BRAND_LIME};
    color: {FOREST_DEEP};
    border-color: {LIME_DEEP};
}}
QPushButton:focus {{
    border-color: {BRAND_LIME};
}}
QPushButton::menu-indicator {{
    image: url({icons["arrow_on_button"]});
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 8px;
    height: 8px;
    right: 6px;
}}
QPushButton:disabled {{
    background-color: {t.disabled_bg};
    color: {t.disabled_text};
    border-color: {t.border};
}}

/* ---------- Text inputs ---------- */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {t.base};
    color: {t.text};
    border: 1px solid {t.border};
    border-radius: 5px;
    padding: 1px 4px;
    selection-background-color: {t.accent};
    selection-color: {t.accent_text};
    placeholder-text-color: {t.placeholder};
}}
QLineEdit:hover, QPlainTextEdit:hover, QTextEdit:hover,
QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border-color: {FERN};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {t.accent};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background-color: {t.disabled_bg};
    color: {t.disabled_text};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 18px;
    border: none;
}}
QComboBox::down-arrow {{
    /* Styling ::drop-down drops the native arrow, so draw our own. */
    image: url({icons["arrow"]});
    width: 10px;
    height: 10px;
}}
QComboBox::down-arrow:disabled {{
    image: url({icons["arrow_disabled"]});
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    width: 16px;
    border: none;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-position: top right;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-position: bottom right;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url({icons["arrow_up"]});
    width: 8px;
    height: 8px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url({icons["arrow"]});
    width: 8px;
    height: 8px;
}}
QComboBox QAbstractItemView {{
    background-color: {t.base};
    color: {t.text};
    border: 1px solid {t.accent};
    selection-background-color: {t.accent};
    selection-color: {t.accent_text};
    outline: none;
}}

/* ---------- Check boxes ---------- */
QCheckBox::indicator, QTableView::indicator, QListView::indicator {{
    width: 12px;
    height: 12px;
    background-color: {t.base};
    border: 2px solid {FERN};
    border-radius: 3px;
}}
QCheckBox::indicator:hover {{
    border-color: {BRAND_LIME};
}}
QCheckBox::indicator:checked, QTableView::indicator:checked, QListView::indicator:checked {{
    background-color: {BRAND_LIME};
    border-color: {BRAND_LIME};
    image: url({icons["check"]});
}}
QCheckBox::indicator:disabled {{
    background-color: {t.disabled_bg};
    border-color: {t.disabled_text};
}}

/* ---------- Lists, tables, headers ---------- */
QListWidget, QTableWidget, QTableView, QListView, QTreeView {{
    background-color: {t.base};
    alternate-background-color: {t.alt_base};
    color: {t.text};
    border: none;
    border-radius: 6px;
    gridline-color: {t.border};
    selection-background-color: {t.accent};
    selection-color: {t.accent_text};
}}
QHeaderView::section {{
    background-color: {BRAND_FOREST};
    color: {BRAND_WHITE};
    border: none;
    border-right: 1px solid {FOREST_DEEP};
    padding: 4px 6px;
    font-weight: bold;
}}
QTableCornerButton::section {{
    background-color: {BRAND_FOREST};
    border: none;
}}

/* ---------- Tabs ---------- */
QTabWidget::pane {{
    border: none;
    border-top: 2px solid {t.alt_base};
}}
QTabBar::tab {{
    background-color: transparent;
    color: {t.text_muted};
    border: none;
    border-bottom: 3px solid transparent;
    padding: 5px 14px;
    margin-right: 2px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
}}
QTabBar::tab:hover {{
    color: {t.text};
    border-bottom-color: {FERN};
}}
QTabBar::tab:selected {{
    background-color: {t.alt_base};
    color: {t.text};
    border-bottom-color: {BRAND_LIME};
}}

/* ---------- Sliders ---------- */
QSlider::groove:horizontal {{
    height: 6px;
    background-color: {t.border};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {BRAND_FOREST}, stop:1 {BRAND_LIME});
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background-color: {BRAND_WHITE};
    border: 3px solid {BRAND_LIME};
    width: 10px;
    height: 10px;
    margin: -5px 0px;
    border-radius: 8px;
}}
QSlider::handle:horizontal:hover {{
    border-color: {FOREST_BRIGHT};
}}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{
    background-color: {t.disabled_bg};
    border-color: {t.disabled_text};
}}

/* ---------- Progress bars ---------- */
QProgressBar {{
    background-color: {t.base};
    color: {t.text};
    border: 1px solid {t.border};
    border-radius: 5px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {BRAND_FOREST}, stop:0.6 {FERN}, stop:1 {BRAND_LIME});
    border-radius: 4px;
}}

/* ---------- Scrollbars ---------- */
QScrollBar:vertical, QScrollBar:horizontal {{
    background-color: transparent;
    border: none;
    margin: 0px;
}}
QScrollBar:vertical {{ width: 10px; }}
QScrollBar:horizontal {{ height: 10px; }}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background-color: {t.border};
    border-radius: 4px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{ min-height: 24px; }}
QScrollBar::handle:horizontal {{ min-width: 24px; }}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{
    background-color: {FERN};
}}
QScrollBar::add-line, QScrollBar::sub-line,
QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
    border: none;
    width: 0px;
    height: 0px;
}}

QSplitter::handle {{
    background-color: {t.border};
}}
QSplitter::handle:hover {{
    background-color: {BRAND_LIME};
}}
"""
