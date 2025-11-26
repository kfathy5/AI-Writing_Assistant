"""
Integration tests for the Grammar Check API endpoints.

Tests cover:
- Successful grammar checking
- Input validation
- Error handling
- Response format validation
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    """Create a test client for the FastAPI application."""
    with TestClient(app) as test_client:
        yield test_client


class TestHealthEndpoints:
    """Test suite for health check endpoints."""

    def test_root_endpoint(self, client):
        """Test the root endpoint returns basic info."""
        response = client.get("/")
        assert response.status_code == 200

        data = response.json()
        assert "service" in data
        assert "version" in data
        assert "status" in data
        assert data["status"] == "running"

    def test_health_endpoint(self, client):
        """Test the detailed health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "engines" in data
        assert "spacy" in data["engines"]
        assert "language_tool" in data["engines"]


class TestGrammarCheckEndpoint:
    """Test suite for the grammar check endpoint."""

    def test_simple_text(self, client):
        """Test checking simple correct text."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "This is a correct sentence.", "language": "en"}
        )
        assert response.status_code == 200

        data = response.json()
        assert "issues" in data
        assert "meta" in data
        assert isinstance(data["issues"], list)
        assert "processing_ms" in data["meta"]

    def test_spelling_error_detection(self, client):
        """Test that spelling errors are detected."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "This sentense has a speling mistake.", "language": "en"}
        )
        assert response.status_code == 200

        data = response.json()
        issues = data["issues"]

        # Should detect at least one spelling error
        spelling_issues = [i for i in issues if i["error_type"] == "spelling"]
        assert len(spelling_issues) >= 1

    def test_capitalization_error_detection(self, client):
        """Test that capitalization errors are detected."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "this sentence starts with lowercase.", "language": "en"}
        )
        assert response.status_code == 200

        data = response.json()
        issues = data["issues"]

        # Should detect capitalization error
        cap_issues = [i for i in issues if i["error_type"] == "capitalization"]
        assert len(cap_issues) >= 1

    def test_issue_format(self, client):
        """Test that issues have the correct format."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "this is a tset.", "language": "en"}
        )
        assert response.status_code == 200

        data = response.json()

        if data["issues"]:
            issue = data["issues"][0]
            assert "id" in issue
            assert "start" in issue
            assert "end" in issue
            assert "error_type" in issue
            assert "message" in issue
            assert "suggestions" in issue

            # Validate offset types
            assert isinstance(issue["start"], int)
            assert isinstance(issue["end"], int)
            assert issue["start"] >= 0
            assert issue["end"] > issue["start"]

    def test_suggestions_provided(self, client):
        """Test that suggestions are provided for errors."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "I recieved the package yesterday.", "language": "en"}
        )
        assert response.status_code == 200

        data = response.json()
        issues = data["issues"]

        # Find spelling issues with suggestions
        spelling_with_suggestions = [
            i for i in issues
            if i["error_type"] == "spelling" and len(i["suggestions"]) > 0
        ]
        # Should have at least one suggestion for 'recieved'
        assert len(spelling_with_suggestions) >= 1


class TestInputValidation:
    """Test suite for input validation."""

    def test_empty_text(self, client):
        """Test that empty text is rejected."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "", "language": "en"}
        )
        assert response.status_code == 422

    def test_whitespace_only_text(self, client):
        """Test that whitespace-only text is rejected."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "   \n\t  ", "language": "en"}
        )
        assert response.status_code == 422

    def test_text_too_long(self, client):
        """Test that excessively long text is rejected."""
        long_text = "a" * 6000  # Exceeds 5000 char limit
        response = client.post(
            "/api/check_grammar",
            json={"text": long_text, "language": "en"}
        )
        assert response.status_code == 422

    def test_missing_text_field(self, client):
        """Test that missing text field is rejected."""
        response = client.post(
            "/api/check_grammar",
            json={"language": "en"}
        )
        assert response.status_code == 422

    def test_default_language(self, client):
        """Test that language defaults to 'en' if not provided."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "Test sentence."}
        )
        assert response.status_code == 200


class TestMetadata:
    """Test suite for response metadata."""

    def test_processing_time_reported(self, client):
        """Test that processing time is reported."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "This is a test sentence."}
        )
        assert response.status_code == 200

        data = response.json()
        assert "meta" in data
        assert "processing_ms" in data["meta"]
        assert isinstance(data["meta"]["processing_ms"], int)
        assert data["meta"]["processing_ms"] >= 0

    def test_issue_count_reported(self, client):
        """Test that issue count is reported."""
        response = client.post(
            "/api/check_grammar",
            json={"text": "This is a test sentence."}
        )
        assert response.status_code == 200

        data = response.json()
        assert "issue_count" in data["meta"]
        assert data["meta"]["issue_count"] == len(data["issues"])


class TestConfigEndpoint:
    """Test suite for the configuration endpoint."""

    def test_config_response(self, client):
        """Test that config endpoint returns expected fields."""
        response = client.get("/api/config")
        assert response.status_code == 200

        data = response.json()
        assert "max_text_length" in data
        assert "min_text_length" in data
        assert "supported_languages" in data
        assert "features" in data

    def test_config_values(self, client):
        """Test that config values are reasonable."""
        response = client.get("/api/config")
        data = response.json()

        assert data["max_text_length"] == 5000
        assert data["min_text_length"] == 1
        assert "en" in data["supported_languages"]
        assert data["features"]["grammar_checker"] is True


class TestFutureEndpoints:
    """Test suite for future feature endpoints."""

    def test_summarize_not_implemented(self, client):
        """Test that summarize endpoint returns 501."""
        response = client.post(
            "/api/summarize",
            json={"text": "Test text."}
        )
        assert response.status_code == 501

    def test_outline_not_implemented(self, client):
        """Test that outline endpoint returns 501."""
        response = client.post(
            "/api/outline",
            json={"text": "Test text."}
        )
        assert response.status_code == 501
