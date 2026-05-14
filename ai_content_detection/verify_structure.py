#!/usr/bin/env python3
"""
Verify the project structure and file integrity.
"""

import os
import sys
from pathlib import Path

REQUIRED_DIRS = [
    "v1/api/endpoints",
    "v1/analyzers",
    "v1/services",
    "v1/preprocessing",
    "v1/models",
    "v1/core",
    "v1/utils",
    "tests",
    "model_cache",
]

REQUIRED_FILES = [
    "main.py",
    "requirements.txt",
    "Dockerfile",
    "docker-compose.yml",
    ".env",
    "README.md",
    "pyproject.toml",
    "v1/__init__.py",
    "v1/api/__init__.py",
    "v1/api/router.py",
    "v1/api/endpoints/__init__.py",
    "v1/api/endpoints/detection.py",
    "v1/api/endpoints/health.py",
    "v1/analyzers/__init__.py",
    "v1/analyzers/base_analyzer.py",
    "v1/analyzers/transformer_analyzer.py",
    "v1/analyzers/perplexity_analyzer.py",
    "v1/analyzers/grammar_analyzer.py",
    "v1/analyzers/topic_analyzer.py",
    "v1/analyzers/style_analyzer.py",
    "v1/analyzers/spoken_analyzer.py",
    "v1/analyzers/openai_analyzer.py",
    "v1/services/__init__.py",
    "v1/services/detection_service.py",
    "v1/services/ensemble_service.py",
    "v1/preprocessing/__init__.py",
    "v1/preprocessing/text_preprocessor.py",
    "v1/models/__init__.py",
    "v1/models/response_models.py",
    "v1/core/__init__.py",
    "v1/core/config.py",
    "v1/core/logger.py",
    "v1/core/middleware.py",
    "v1/core/exceptions.py",
    "v1/core/constants.py",
    "v1/utils/__init__.py",
    "v1/utils/scoring_utils.py",
    "v1/utils/text_utils.py",
    "v1/utils/validators.py",
    "v1/utils/async_utils.py",
    "tests/__init__.py",
    "tests/test_api.py",
    "tests/test_detection.py",
]

def verify():
    """Verify project structure."""
    base_dir = Path(__file__).parent
    errors = []
    
    # Check directories
    print("Checking directories...")
    for dir_path in REQUIRED_DIRS:
        full_path = base_dir / dir_path
        if not full_path.exists():
            errors.append(f"Missing directory: {dir_path}")
        elif not full_path.is_dir():
            errors.append(f"Not a directory: {dir_path}")
        else:
            print(f"  ✓ {dir_path}")
    
    # Check files
    print("\nChecking files...")
    for file_path in REQUIRED_FILES:
        full_path = base_dir / file_path
        if not full_path.exists():
            errors.append(f"Missing file: {file_path}")
        elif not full_path.is_file():
            errors.append(f"Not a file: {file_path}")
        else:
            print(f"  ✓ {file_path}")
    
    # Check Python syntax
    print("\nChecking Python syntax...")
    py_files = list(base_dir.rglob("*.py"))
    for py_file in py_files:
        if "__pycache__" in str(py_file):
            continue
        try:
            with open(py_file, "r") as f:
                compile(f.read(), str(py_file), "exec")
        except SyntaxError as e:
            errors.append(f"Syntax error in {py_file}: {e}")
    
    print(f"  Checked {len(py_files)} Python files")
    
    # Report
    print("\n" + "=" * 60)
    if errors:
        print("❌ VERIFICATION FAILED\n")
        for error in errors:
            print(f"  • {error}")
        return False
    else:
        print("✅ VERIFICATION PASSED\n")
        print(f"✓ All {len(REQUIRED_DIRS)} directories present")
        print(f"✓ All {len(REQUIRED_FILES)} files present")
        print(f"✓ Python syntax valid for {len(py_files)} files")
        return True

if __name__ == "__main__":
    success = verify()
    sys.exit(0 if success else 1)
