"""
Pytest configuration and shared fixtures for fabric inspection tests.
"""
import json
from pathlib import Path
from typing import Generator

import cv2
import numpy as np
import pytest
from flask import Flask

from app import create_app
from app.config import Config


class TestConfig(Config):
    """Test-specific configuration"""
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    UPLOAD_FOLDER = Path(__file__).parent / "temp" / "uploads"
    PROCESSED_FOLDER = Path(__file__).parent / "temp" / "processed"


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Directory containing test images and data"""
    return Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def baseline_results_path() -> Path:
    """Path to baseline results for regression testing"""
    return Path(__file__).parent / "baseline_results.json"


@pytest.fixture
def app() -> Generator[Flask, None, None]:
    """Create Flask app for testing"""
    app = create_app(TestConfig)

    # Ensure test directories exist
    TestConfig.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    TestConfig.PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

    with app.app_context():
        yield app

    # Cleanup handled by temp directory


@pytest.fixture
def client(app: Flask):
    """Flask test client"""
    return app.test_client()


@pytest.fixture
def synthetic_knitted_image() -> np.ndarray:
    """
    Generate synthetic knitted fabric image for testing.
    512x512 grayscale with knit-like texture pattern.
    """
    size = 512
    image = np.zeros((size, size, 3), dtype=np.uint8)

    # Create knit-like horizontal ridges
    for y in range(0, size, 8):
        cv2.line(image, (0, y), (size, y), (180, 180, 180), 2)

    # Add some noise for texture
    noise = np.random.randint(0, 30, (size, size, 3), dtype=np.uint8)
    image = cv2.add(image, noise)

    # Base gray color
    image = cv2.addWeighted(image, 0.7, np.full_like(image, 150), 0.3, 0)

    return image


@pytest.fixture
def synthetic_woven_image() -> np.ndarray:
    """
    Generate synthetic woven fabric image for testing.
    512x512 with crosshatch weave pattern.
    """
    size = 512
    image = np.full((size, size, 3), 160, dtype=np.uint8)

    # Create woven crosshatch pattern
    for i in range(0, size, 4):
        cv2.line(image, (i, 0), (i, size), (170, 170, 170), 1)
        cv2.line(image, (0, i), (size, i), (170, 170, 170), 1)

    # Add texture noise
    noise = np.random.randint(0, 20, (size, size, 3), dtype=np.uint8)
    image = cv2.add(image, noise)

    return image


@pytest.fixture
def synthetic_defect_image() -> np.ndarray:
    """
    Generate synthetic fabric with obvious defect for testing.
    512x512 with a hole/tear defect.
    """
    size = 512
    image = np.full((size, size, 3), 150, dtype=np.uint8)

    # Add base texture
    for y in range(0, size, 8):
        cv2.line(image, (0, y), (size, y), (160, 160, 160), 2)

    # Add prominent defect - dark hole
    cv2.circle(image, (256, 256), 40, (30, 30, 30), -1)
    cv2.circle(image, (256, 256), 42, (60, 60, 60), 2)

    return image


@pytest.fixture
def load_baseline_results(baseline_results_path: Path) -> dict:
    """Load baseline results for comparison"""
    if not baseline_results_path.exists():
        return {}

    with open(baseline_results_path, 'r') as f:
        return json.load(f)


@pytest.fixture
def save_baseline_result(baseline_results_path: Path):
    """Factory fixture to save a baseline result"""
    def _save(test_name: str, result: dict):
        baseline = {}
        if baseline_results_path.exists():
            with open(baseline_results_path, 'r') as f:
                baseline = json.load(f)

        baseline[test_name] = result

        baseline_results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(baseline_results_path, 'w') as f:
            json.dump(baseline, f, indent=2)

    return _save
