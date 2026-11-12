"""Unit tests for elements/utils/misc.py's small formatting/rounding helpers."""

import pytest

from elements.utils.misc import decimals_from_step, prettify, smart_round

pytestmark = pytest.mark.unit


class TestPrettify:
    def test_replaces_underscores_with_spaces(self):
        assert prettify("motion_blur") == "Motion blur"

    def test_capitalizes_only_first_letter(self):
        assert prettify("SENSOR_WIDTH_PIXELS") == "Sensor width pixels"

    def test_single_word(self):
        assert prettify("height") == "Height"

    def test_empty_string(self):
        assert prettify("") == ""


class TestSmartRound:
    def test_zero_stays_zero(self):
        assert smart_round(0) == 0.0

    def test_rounds_to_requested_significant_figures(self):
        assert smart_round(3.14159265, max_significant=3) == pytest.approx(3.14)

    def test_negative_numbers(self):
        assert smart_round(-3.14159265, max_significant=3) == pytest.approx(-3.14)

    def test_large_numbers_round_to_nearest_order_of_magnitude(self):
        # 3 significant figures of 123456 is 123000, not 123.456.
        assert smart_round(123456, max_significant=3) == pytest.approx(123000)

    def test_already_exact_value_is_unchanged(self):
        assert smart_round(60.0, max_significant=6) == pytest.approx(60.0)

    def test_default_max_significant_is_generous(self):
        # With the default max_significant=30, ordinary values should pass through unchanged.
        assert smart_round(0.1 + 0.2) == pytest.approx(0.3)


class TestDecimalsFromStep:
    def test_step_of_one_needs_no_decimals(self):
        assert decimals_from_step(1) == 0

    def test_step_of_point_one_needs_one_decimal(self):
        assert decimals_from_step(0.1) == 1

    def test_step_of_point_zero_one_needs_two_decimals(self):
        assert decimals_from_step(0.01) == 2

    def test_step_larger_than_one_still_returns_zero(self):
        assert decimals_from_step(50) == 0

    def test_non_positive_step_falls_back_to_six(self):
        assert decimals_from_step(0) == 6
        assert decimals_from_step(-1) == 6
