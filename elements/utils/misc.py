import math


def prettify(text: str) -> str:
    """Turn a snake_case identifier into a display label, e.g. "motion_blur" -> "Motion blur"."""
    # Replace underscores with spaces
    text = text.replace("_", " ")

    # Capitalize first letter, lowercase the rest
    return text.capitalize()


def smart_round(x: float, max_significant: int = 30) -> float:
    """Round `x` to at most `max_significant` significant figures."""
    if x == 0:
        return 0.0
    order = math.floor(math.log10(abs(x)))
    tol = 10**(order - (max_significant - 1))
    return round(x / tol) * tol


def decimals_from_step(step: float) -> int:
    """Return number of decimals needed for formatting."""
    if step <= 0:
        return 6  # fallback
    return max(0, -int(math.floor(math.log10(step))))
