#!/bin/bash
# Production startup script for the Autonomous Agent Platform backend.
# Runs migrations then starts Uvicorn with multiple workers.

set -e

echo "=== Autonomous Agent Platform — Starting ==="

# Verify required environment variables
: "${DATABASE_URL:?DATABASE_URL is required}"
: "${SECRET_KEY:?SECRET_KEY is required}"

if [ -z "$OPENAI_API_KEY" ] && [ -z "$GROQ_API_KEY" ]; then
  echo "WARNING: Neither OPENAI_API_KEY nor GROQ_API_KEY is set."
fi

# Run database migrations
echo "Running database migrations..."
alembic upgrade head
echo "Migrations complete."

# Create upload directory
mkdir -p "${UPLOAD_DIR:-./uploads}"

# Seed workflow templates (idempotent)
python scripts/seed_db.py

# Start server
WORKERS="${WORKERS:-2}"
echo "Starting Uvicorn with $WORKERS workers..."

exec uvicorn backend.main:app \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  --workers "$WORKERS" \
  --proxy-headers \
  --forwarded-allow-ips='*'
