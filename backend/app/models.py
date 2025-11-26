"""
Pydantic models for request/response validation.
Defines the data structures used throughout the API.
"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Literal, Dict, Any, Optional

from .config import settings


# =============================================================================
# Request Models
# =============================================================================

class TextRequest(BaseModel):
    """
    Request model for text analysis endpoints.
    Validates and sanitizes incoming text data.
    """
    text: str = Field(
        ...,
        min_length=settings.MIN_TEXT_LENGTH,
        max_length=settings.MAX_TEXT_LENGTH,
        description="The text to analyze"
    )
    language: str = Field(
        default="en",
        description="Language code (currently only 'en' supported)"
    )

    @field_validator('text')
    @classmethod
    def strip_and_validate_text(cls, v: str) -> str:
        """Strip whitespace and validate text content."""
        stripped = v.strip()
        if not stripped:
            raise ValueError("Text cannot be empty or whitespace only")
        return stripped

    class Config:
        json_schema_extra = {
            "example": {
                "text": "This is a sample text to check for grammar errors.",
                "language": "en"
            }
        }


# =============================================================================
# Response Models
# =============================================================================

class Issue(BaseModel):
    """
    Represents a single grammar/spelling/style issue found in the text.

    Attributes:
        id: Unique identifier for this issue (format: "{source}_{index}")
        start: 0-based character offset where the issue begins
        end: 0-based character offset where the issue ends (exclusive)
        error_type: Category of the error
        message: Human-readable description of the issue
        suggestions: List of replacement suggestions (max 5)
        rule: Identifier of the rule that triggered this issue
    """
    id: str = Field(
        ...,
        description="Unique identifier for this issue"
    )
    start: int = Field(
        ...,
        ge=0,
        description="Start character offset (0-based)"
    )
    end: int = Field(
        ...,
        ge=0,
        description="End character offset (exclusive)"
    )
    error_type: Literal["spelling", "grammar", "capitalization", "punctuation", "structure"] = Field(
        ...,
        description="Type/category of the error"
    )
    message: str = Field(
        ...,
        description="Human-readable error description"
    )
    suggestions: List[str] = Field(
        default_factory=list,
        max_length=settings.MAX_SUGGESTIONS,
        description="Suggested replacements"
    )
    rule: Optional[str] = Field(
        default=None,
        description="Rule identifier that triggered this issue"
    )

    @field_validator('end')
    @classmethod
    def end_must_be_greater_than_start(cls, v: int, info) -> int:
        """Ensure end offset is greater than start offset."""
        start = info.data.get('start', 0)
        if v <= start:
            raise ValueError("end must be greater than start")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "id": "lt_0",
                "start": 0,
                "end": 4,
                "error_type": "spelling",
                "message": "Possible spelling mistake",
                "suggestions": ["This"],
                "rule": "MORFOLOGIK_RULE_EN_US"
            }
        }


class GrammarResponse(BaseModel):
    """
    Response model for grammar check endpoint.
    Contains all detected issues and metadata.
    """
    issues: List[Issue] = Field(
        default_factory=list,
        description="List of detected issues"
    )
    meta: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata about the analysis"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "issues": [
                    {
                        "id": "lt_0",
                        "start": 0,
                        "end": 4,
                        "error_type": "spelling",
                        "message": "Possible spelling mistake",
                        "suggestions": ["This"],
                        "rule": "MORFOLOGIK_RULE_EN_US"
                    }
                ],
                "meta": {
                    "processing_ms": 142,
                    "issue_count": 1
                }
            }
        }


# =============================================================================
# Future Models (Summarizer, Outline Generator)
# =============================================================================

class SummarizeRequest(TextRequest):
    """Request model for summarization endpoint (future feature)."""
    max_length: int = Field(
        default=150,
        ge=50,
        le=500,
        description="Maximum summary length in words"
    )


class SummarizeResponse(BaseModel):
    """Response model for summarization endpoint (future feature)."""
    summary: str = Field(..., description="Generated summary")
    meta: Dict[str, Any] = Field(default_factory=dict)


class OutlineRequest(TextRequest):
    """Request model for outline generation endpoint (future feature)."""
    max_points: int = Field(
        default=5,
        ge=3,
        le=10,
        description="Maximum number of outline points"
    )


class OutlineResponse(BaseModel):
    """Response model for outline generation endpoint (future feature)."""
    outline: List[str] = Field(default_factory=list, description="Generated outline points")
    meta: Dict[str, Any] = Field(default_factory=dict)


# =============================================================================
# Error Response Models
# =============================================================================

class ErrorDetail(BaseModel):
    """Standard error response format."""
    detail: str = Field(..., description="Error message")
    code: Optional[str] = Field(default=None, description="Error code")


class ValidationErrorDetail(BaseModel):
    """Validation error response format."""
    loc: List[str] = Field(..., description="Location of the error")
    msg: str = Field(..., description="Error message")
    type: str = Field(..., description="Error type")
