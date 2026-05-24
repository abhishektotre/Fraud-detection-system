# Use slim python image for lighter container footprint
FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY data/ ./data/
COPY models/ ./models/

# Execute synthetic data generation & model training during build
# to ensure container is shipped with a fully functional model
RUN python src/generator.py && python src/train.py

# Expose API port
EXPOSE 8000

# Command to launch the API and dashboard service
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
