class ParameterOption:
    """A single tunable model parameter and its allowed range."""
    def __init__(self, parameter: str, minimum: float, maximum: float, value: str, step: float) -> None:
        self.parameter = parameter
        self.minimum = minimum
        self.maximum = maximum
        self.value = value
        self.step = step

    def get_value(self) -> int | float | str | None:
        """Parse `value` as int, then float, falling back to the raw string."""
        try:
            return int(self.value)
        except Exception as e:
            try:
                return float(self.value)
            except Exception as e:
                try:
                    return self.value
                except Exception as e:
                    return None
