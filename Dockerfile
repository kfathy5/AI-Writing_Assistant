# Hugging Face Spaces Dockerfile
# Grammar Checker Application

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies including Java (required for LanguageTool)
RUN apt-get update && apt-get install -y \
    build-essential \
    default-jre \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy language model
RUN python -m spacy download en_core_web_sm

# Copy backend application code
COPY backend/app ./app

# Copy frontend static files
COPY frontend ./static

# Create non-root user for security (HF Spaces requirement)
RUN useradd -m -u 1000 user
USER user

# Set environment variables
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    GRAMMAR_LOG_LEVEL=INFO

# Expose port 7860 (Hugging Face Spaces default)
EXPOSE 7860

# Start the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
