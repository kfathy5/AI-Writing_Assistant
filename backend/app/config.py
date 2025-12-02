"""
Configuration module for the Writing AI Assistant.
Centralizes all tunable parameters for easy modification.
"""

from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    """
    Application configuration settings.
    These can be overridden via environment variables.
    """

    # API Configuration
    API_TITLE: str = "Writing AI Assistant"
    API_VERSION: str = "1.0.0"
    API_DESCRIPTION: str = "Local NLP-powered grammar checking service"

    # Text Processing Limits
    MAX_TEXT_LENGTH: int = 5000
    MIN_TEXT_LENGTH: int = 1

    # NLP Engine Configuration
    SPACY_MODEL: str = "en_core_web_sm"
    LANGTOOL_LANGUAGE: str = "en-US"

    # Performance Settings
    MAX_SUGGESTIONS: int = 5  # Maximum suggestions per issue

    # Structure Rule Thresholds
    RUN_ON_SENTENCE_THRESHOLD: int = 40  # Token count for run-on detection
    FRAGMENT_SENTENCE_THRESHOLD: int = 3  # Token count for fragment detection

    # Proper Noun Detection
    ENABLE_PROPER_NOUN_DETECTION: bool = True  # Feature flag for easy enable/disable
    PROPER_NOUN_ENTITY_TYPES: List[str] = ["PERSON", "ORG", "GPE", "NORP", "FAC", "LOC"]
    MAX_PROPER_NOUN_SUGGESTIONS: int = 3

    # CORS Settings (adjust for production)
    CORS_ORIGINS: List[str] = ["*"]
    CORS_ALLOW_CREDENTIALS: bool = False  # Must be False when using "*" origins
    CORS_ALLOW_METHODS: List[str] = ["*"]
    CORS_ALLOW_HEADERS: List[str] = ["*"]

    # Future Features
    ENABLE_LLM_LAYER: bool = False  # For optional Ollama integration
    ENABLE_SUMMARIZER: bool = False
    ENABLE_OUTLINE_GENERATOR: bool = False

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    class Config:
        env_prefix = "GRAMMAR_"  # Environment variable prefix
        case_sensitive = False


# Singleton settings instance
settings = Settings()
