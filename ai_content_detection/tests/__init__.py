"""
Init file for tests.
"""

import pytest

# Configure pytest
pytest_plugins = []

def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line(
        "markers", "asyncio: mark test as async"
    )
