# Dockerfile
FROM python:3.8-slim

# System build deps (adjust if you need CUDA toolchain separately)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 && \
    rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -ms /bin/bash appuser

WORKDIR /app

# Copy only dependency markers first for layer caching
COPY workspace/auto_requirements.txt /app/workspace/auto_requirements.txt
COPY agent /app/agent
COPY pipeline /app/pipeline
COPY .agentignore /app/.agentignore
COPY cxr4xai-agent /app/cxr4xai-agent

# Install only the minimal deps needed for the agent bootstrapper itself
RUN pip install --no-cache-dir -U pip wheel setuptools \
    && pip install --no-cache-dir fastapi uvicorn "python-dotenv" "httpx" "pydantic" "python-multipart" \
    && pip install --no-cache-dir "tenacity" "orjson" "pipreqs"

# Pre-install core pipeline dependencies from auto_requirements.txt
RUN pip install --no-cache-dir \
    numpy \
    Pillow \
    matplotlib \
    Requests \
    starlette \
    streamlit \
    torch \
    torchvision \
    transformers

# Give appuser ownership of the app directory (needed for pip installs)
RUN chown -R appuser:appuser /app

# Drop privileges
USER appuser

# Expose service port
EXPOSE 8081

# Default command: run the agent bootstrapper (scans, installs, then launches API)
CMD ["python", "-m", "agent.agent"]
