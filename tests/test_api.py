"""Tests for the FastAPI application."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


class TestHealthEndpoint:
    def test_health(self):
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "models_loaded" in data


class TestModelsEndpoint:
    def test_list_models(self):
        response = client.get("/api/models")
        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        model_names = [m["name"] for m in data["models"]]
        assert "crnn" in model_names
        assert "trocr" in model_names


class TestRecognizeEndpoint:
    def test_recognize_no_file(self):
        response = client.post("/api/recognize")
        assert response.status_code == 422  # Validation error

    def test_recognize_with_image(self):
        # Create a dummy test image
        img = np.full((64, 200), 200, dtype=np.uint8)
        _, img_encoded = __import__("cv2").imencode(".png", img)
        img_bytes = img_encoded.tobytes()

        response = client.post(
            "/api/recognize",
            files={"file": ("test.png", io.BytesIO(img_bytes), "image/png")},
            data={"model_name": "crnn"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "success" in data
        assert "full_text" in data
        assert "lines" in data


class TestAnnotateEndpoint:
    def test_submit_annotation(self):
        response = client.post(
            "/api/annotate",
            json={
                "image_path": "test.png",
                "original_text": "hello",
                "corrected_text": "hallo",
                "line_index": 0,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True


class TestRootEndpoint:
    def test_root(self):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
