"""
Custom exception classes for the AI Content Detection API.
"""


class DetectionException(Exception):
    """Base exception for detection errors."""

    def __init__(self, message: str, status_code: int = 400):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class InvalidInputException(DetectionException):
    """Raised when input validation fails."""

    def __init__(self, message: str):
        super().__init__(message, status_code=400)


class ModelLoadException(DetectionException):
    """Raised when model loading fails."""

    def __init__(self, message: str):
        super().__init__(message, status_code=500)


class AnalysisException(DetectionException):
    """Raised when analysis fails."""

    def __init__(self, message: str):
        super().__init__(message, status_code=500)


class ProcessingTimeoutException(DetectionException):
    """Raised when analysis times out."""

    def __init__(self, message: str):
        super().__init__(message, status_code=504)
