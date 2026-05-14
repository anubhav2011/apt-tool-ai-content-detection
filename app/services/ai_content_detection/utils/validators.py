"""
Validators for input data.
"""

from ..core.exceptions import InvalidInputException


def validate_text_length(text: str, min_chars: int = 20, max_chars: int = 8000) -> None:
    """Validate text length."""
    if not text or not isinstance(text, str):
        raise InvalidInputException("Text must be a non-empty string")

    if len(text) < min_chars:
        raise InvalidInputException(
            f"Text too short. Minimum {min_chars} characters required."
        )

    if len(text) > max_chars:
        raise InvalidInputException(
            f"Text too long. Maximum {max_chars} characters allowed."
        )


def validate_probability(prob: float, name: str = "Probability") -> None:
    """Validate probability value."""
    if not isinstance(prob, (int, float)):
        raise InvalidInputException(f"{name} must be a number")

    if not 0.0 <= prob <= 1.0:
        raise InvalidInputException(f"{name} must be between 0.0 and 1.0")


def validate_weight(weight: float, name: str = "Weight") -> None:
    """Validate weight value."""
    if not isinstance(weight, (int, float)):
        raise InvalidInputException(f"{name} must be a number")

    if weight < 0.0:
        raise InvalidInputException(f"{name} must be non-negative")
