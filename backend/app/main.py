"""
FastAPI Application for the Writing AI Assistant.

This is the main entry point for the Grammar Checker API.
It provides REST endpoints for grammar checking and other
text analysis features.

Run with: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import time

from .config import settings
from .models import (
    TextRequest,
    GrammarResponse,
    Issue,
    ErrorDetail
)
from .nlp_pipeline import (
    init_engines,
    analyze_text,
    get_engines_status,
    shutdown_engines
)
from .logging_utils import (
    logger,
    log_request,
    log_startup,
    log_shutdown,
    log_error
)


# =============================================================================
# Application Lifecycle
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle events.
    Handles startup (engine loading) and shutdown (cleanup).
    """
    # Startup
    logger.info("Starting Writing AI Assistant...")
    try:
        loaded_engines = init_engines()
        log_startup(loaded_engines)
    except Exception as e:
        log_error(e, "startup")
        raise

    yield

    # Shutdown
    logger.info("Shutting down...")
    shutdown_engines()
    log_shutdown()


# =============================================================================
# FastAPI Application
# =============================================================================

app = FastAPI(
    title=settings.API_TITLE,
    description=settings.API_DESCRIPTION,
    version=settings.API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
    allow_methods=settings.CORS_ALLOW_METHODS,
    allow_headers=settings.CORS_ALLOW_HEADERS,
)


# =============================================================================
# Exception Handlers
# =============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions with consistent error format."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "code": f"HTTP_{exc.status_code}"}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    log_error(exc, f"request to {request.url.path}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal error occurred. Please try again.",
            "code": "INTERNAL_ERROR"
        }
    )


# =============================================================================
# Health & Status Endpoints
# =============================================================================

@app.get("/", tags=["Frontend"])
async def root():
    """Serve the frontend application at root."""
    # Docker container path: /app/static/index.html
    index_file = Path(__file__).parent.parent / "static" / "index.html"
    if not index_file.exists():
        # Fallback for local development: backend/../frontend
        index_file = Path(__file__).parent.parent.parent / "frontend" / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    # Fallback to JSON if frontend not found
    return JSONResponse({
        "service": settings.API_TITLE,
        "version": settings.API_VERSION,
        "status": "running",
        "message": "Frontend not found. Visit /docs for API documentation."
    })


@app.get("/health", tags=["Health"])
async def health_check():
    """
    Detailed health check endpoint.
    Returns the status of all NLP engines.
    """
    engines = get_engines_status()
    all_healthy = all(engines.values())

    return {
        "status": "healthy" if all_healthy else "degraded",
        "engines": engines,
        "version": settings.API_VERSION
    }


# =============================================================================
# Grammar Check Endpoint
# =============================================================================

@app.post(
    "/api/check_grammar",
    response_model=GrammarResponse,
    tags=["Grammar"],
    summary="Check text for grammar issues",
    description="""
    Analyzes the provided text for grammar, spelling, capitalization,
    and sentence structure issues.

    Returns a list of issues with character offsets for highlighting
    in the UI, along with suggested corrections.
    """
)
async def check_grammar(req: TextRequest):
    """
    Check text for grammar, spelling, and style issues.

    Args:
        req: TextRequest containing the text to analyze

    Returns:
        GrammarResponse with list of issues and metadata

    Raises:
        HTTPException: 503 if NLP engines not ready, 500 on internal error
    """
    # Verify engines are ready
    engines = get_engines_status()
    if not all(engines.values()):
        raise HTTPException(
            status_code=503,
            detail="NLP engines are not initialized. Please wait and try again."
        )

    start_time = time.time()

    try:
        # Run analysis pipeline
        issues, meta = analyze_text(req.text, req.language)

        # Calculate total processing time
        total_ms = int((time.time() - start_time) * 1000)
        meta["processing_ms"] = total_ms

        # Log request
        log_request(
            endpoint="/api/check_grammar",
            text_length=len(req.text),
            issue_count=len(issues),
            processing_ms=total_ms
        )

        return GrammarResponse(issues=issues, meta=meta)

    except RuntimeError as e:
        log_error(e, "check_grammar")
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        log_error(e, "check_grammar")
        raise HTTPException(
            status_code=500,
            detail="An error occurred during text analysis."
        )


# =============================================================================
# Future Endpoints (Placeholders)
# =============================================================================

@app.post("/api/summarize", tags=["Summarizer"], include_in_schema=settings.ENABLE_SUMMARIZER)
async def summarize_text(req: TextRequest):
    """
    Summarize the provided text (Future Feature).

    This endpoint is currently not implemented.
    """
    raise HTTPException(
        status_code=501,
        detail="Summarizer feature is not yet implemented."
    )


@app.post("/api/outline", tags=["Outline"], include_in_schema=settings.ENABLE_OUTLINE_GENERATOR)
async def generate_outline(req: TextRequest):
    """
    Generate an outline from the provided text (Future Feature).

    This endpoint is currently not implemented.
    """
    raise HTTPException(
        status_code=501,
        detail="Outline generator feature is not yet implemented."
    )


# =============================================================================
# Utility Endpoints
# =============================================================================

@app.get("/api/config", tags=["Config"])
async def get_config():
    """
    Get current configuration settings (non-sensitive).
    Useful for debugging and client configuration.
    """
    return {
        "max_text_length": settings.MAX_TEXT_LENGTH,
        "min_text_length": settings.MIN_TEXT_LENGTH,
        "max_suggestions": settings.MAX_SUGGESTIONS,
        "supported_languages": ["en"],
        "features": {
            "grammar_checker": True,
            "summarizer": settings.ENABLE_SUMMARIZER,
            "outline_generator": settings.ENABLE_OUTLINE_GENERATOR,
            "llm_layer": settings.ENABLE_LLM_LAYER
        }
    }


# =============================================================================
# Static File Serving (for Hugging Face Spaces deployment)
# =============================================================================

# Determine static files directory (relative to this file's location)
# In Docker: /app/static (main.py is at /app/app/main.py)
STATIC_DIR = Path(__file__).parent.parent / "static"
if not STATIC_DIR.exists():
    # Fallback for local development: backend/../frontend
    STATIC_DIR = Path(__file__).parent.parent.parent / "frontend"


# Mount static files at root AFTER all API routes (catches CSS, JS requests)
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR)), name="static")


# =============================================================================
# Main Entry Point (for direct execution)
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=7860,  # HF Spaces default port
        reload=True,
        log_level="info"
    )
