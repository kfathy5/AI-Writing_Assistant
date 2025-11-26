---
title: Grammar Checker
emoji: ✍️
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# Writing AI Assistant - Grammar Checker

A lightweight, local NLP-powered grammar checking application that runs entirely on your laptop. Built with Python FastAPI backend and vanilla JavaScript frontend.

## Features

- **Grammar Checking**: Detects grammar errors using LanguageTool
- **Spelling Detection**: Identifies spelling mistakes with suggestions
- **Capitalization Rules**: Custom rules for sentence/text capitalization
- **Sentence Structure**: Detects run-on sentences and fragments
- **Interactive UI**: Click on errors to see suggestions and apply fixes
- **Ignore Options**: Ignore single occurrences or all instances of a word
- **Fully Local**: No cloud dependencies, all processing on your machine

## Project Structure

```
ai-assistantv1/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py           # FastAPI application
│   │   ├── config.py         # Configuration settings
│   │   ├── models.py         # Pydantic data models
│   │   ├── nlp_pipeline.py   # NLP processing logic
│   │   └── logging_utils.py  # Logging utilities
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_nlp_pipeline.py
│   │   └── test_api_grammar.py
│   ├── requirements.txt
│   └── pytest.ini
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── HLD_Grammar_Checker.txt   # High-Level Design document
├── LLD_Grammar_Checker.txt   # Low-Level Design document
└── README.md
```

## Requirements

- Python 3.9 or higher
- 4GB RAM minimum (8GB recommended)
- ~500MB disk space for NLP models

## Installation

### 1. Backend Setup

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm
```

### 2. Start the Backend Server

```bash
# From the backend directory with virtual environment activated
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

- API Documentation: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### 3. Start the Frontend

Option A: Using Python's built-in server
```bash
# From the frontend directory
cd frontend
python -m http.server 5500
```

Option B: Using any static file server (e.g., VS Code Live Server)

Open `http://localhost:5500` in your browser.

## Usage

1. Open the application in your browser
2. Type or paste text into the editor (up to 5000 characters)
3. Click "Check Grammar" or press `Ctrl+Enter`
4. Click on underlined errors to see suggestions
5. Select a suggestion to apply the fix, or use "Ignore"/"Ignore All"

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint - basic health check |
| `/health` | GET | Detailed health check with engine status |
| `/api/check_grammar` | POST | Analyze text for grammar issues |
| `/api/config` | GET | Get configuration settings |
| `/api/summarize` | POST | Summarize text (coming soon) |
| `/api/outline` | POST | Generate outline (coming soon) |

### Check Grammar Request

```json
POST /api/check_grammar
{
    "text": "This is a tset sentence.",
    "language": "en"
}
```

### Check Grammar Response

```json
{
    "issues": [
        {
            "id": "e0",
            "start": 10,
            "end": 14,
            "error_type": "spelling",
            "message": "Possible spelling mistake",
            "suggestions": ["test", "set"],
            "rule": "MORFOLOGIK_RULE_EN_US"
        }
    ],
    "meta": {
        "processing_ms": 142,
        "issue_count": 1
    }
}
```

## Error Types

| Type | Description | Color |
|------|-------------|-------|
| `spelling` | Spelling mistakes | Red |
| `grammar` | Grammar errors | Orange |
| `capitalization` | Capitalization issues | Purple |
| `punctuation` | Punctuation problems | Teal |
| `structure` | Sentence structure (run-on, fragment) | Green |

## Running Tests

```bash
# From the backend directory with virtual environment activated
pytest

# With verbose output
pytest -v

# Run specific test file
pytest tests/test_api_grammar.py -v
```

## Configuration

Configuration can be modified in `backend/app/config.py` or via environment variables with the `GRAMMAR_` prefix:

| Setting | Default | Description |
|---------|---------|-------------|
| `MAX_TEXT_LENGTH` | 5000 | Maximum characters per request |
| `SPACY_MODEL` | en_core_web_sm | spaCy model to use |
| `LANGTOOL_LANGUAGE` | en-US | LanguageTool language |
| `RUN_ON_SENTENCE_THRESHOLD` | 40 | Tokens for run-on detection |
| `LOG_LEVEL` | INFO | Logging verbosity |

## Performance

Typical processing times on a modern laptop:
- Short text (<100 words): ~100-200ms
- Medium text (100-500 words): ~200-400ms
- Long text (500+ words): ~400-800ms

## Troubleshooting

### Backend won't start

1. Ensure virtual environment is activated
2. Verify all dependencies are installed: `pip install -r requirements.txt`
3. Download spaCy model: `python -m spacy download en_core_web_sm`

### LanguageTool errors

LanguageTool requires Java. If you see Java-related errors:
1. Install Java Runtime Environment (JRE) 8 or higher
2. Ensure `java` is in your PATH

### Frontend can't connect to API

1. Verify backend is running on port 8000
2. Check browser console for CORS errors
3. Ensure `CONFIG.API_BASE_URL` in `app.js` matches your backend URL

### High memory usage

- The first request may take longer as models are loaded
- spaCy and LanguageTool together use ~300-500MB RAM
- Consider using a smaller spaCy model if memory is constrained

## Future Enhancements

- [ ] Summarizer feature (using local LLM via Ollama)
- [ ] Outline Generator
- [ ] Additional language support
- [ ] Custom rule definitions
- [ ] Export/save corrected text
- [ ] React/Vue frontend option

## Technology Stack

- **Backend**: Python 3.9+, FastAPI, Pydantic
- **NLP**: spaCy (en_core_web_sm), LanguageTool
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **Testing**: pytest, httpx

## License

This project is provided as-is for educational and personal use.
