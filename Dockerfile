# Dockerfile for Multi-Agent Analytics Platform
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# The demo uses the lean CSV/Redis/ML stack.
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p /app/logs /app/output /app/data /app/models

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV REDIS_HOST=redis
ENV REDIS_PORT=6379

# Expose ports (for dashboard)
EXPOSE 8050

# Run orchestrator
CMD ["python", "-u", "-m", "agents.orchestrator_agent"]
