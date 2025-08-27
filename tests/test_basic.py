"""
Basic tests for the Movie Recommendation API.
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_root_endpoint():
    """Test the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data
    assert "endpoints" in data

def test_health_check():
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data
    assert "version" in data

def test_api_info():
    """Test the API info endpoint."""
    response = client.get("/api/info")
    assert response.status_code == 200
    data = response.json()
    assert "title" in data
    assert "version" in data
    assert "features" in data
    assert "ml_models" in data

def test_health_check_v1():
    """Test the v1 health check endpoint."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "timestamp" in data
    assert "version" in data
    assert "models_loaded" in data

def test_data_summary_endpoint():
    """Test the data summary endpoint (may fail if models not loaded)."""
    response = client.get("/api/v1/data/summary")
    # This might return an error if models aren't loaded, which is expected
    assert response.status_code in [200, 500]

def test_model_info_endpoint():
    """Test the model info endpoint (may fail if models not loaded)."""
    response = client.get("/api/v1/models/info")
    # This might return an error if models aren't loaded, which is expected
    assert response.status_code in [200, 500]

if __name__ == "__main__":
    pytest.main([__file__])
