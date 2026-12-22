# Dockerfile for the spam detection API.
#
# Build the image (from the project folder):
#   docker build -t spam-api .
#
# Run the container:
#   docker run -d --name spam-api -p 8000:8000 spam-api
#
# Then open http://127.0.0.1:8000/docs in a browser.

# 1. Start from an official slim image with Python 3.13 (the version used in development).
FROM python:3.13-slim

# 2. Settings: do not write .pyc files, show logs immediately, and skip pip's cache.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 3. All following commands run inside /app.
WORKDIR /app

# 4. Create a regular (non-root) user to run the API. Running as root is a risk.
RUN useradd --create-home --uid 1000 appuser

# 5. Install the dependencies first. Docker can reuse this layer when only the code changes.
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# 6. Copy the application code and the two frozen model files.
COPY api/ api/
COPY src/ src/
COPY models/spam_model.pkl models/tfidf_vectorizer.pkl models/

# 7. Switch to the non-root user for everything that runs the app.
USER appuser

# 8. Document the port the API listens on. "-p 8000:8000" publishes it to your computer.
EXPOSE 8000

# 9. Docker checks the container's health every 30 seconds by calling /health.
#    The check fails if the API is down or the model is not loaded (/health returns 503).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# 10. Start the API. 0.0.0.0 means "accept connections from outside the container".
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
