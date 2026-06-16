.PHONY: help install dev test lint format migrate docker-up docker-down clean zip

PYTHON := python3
VENV := .venv
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest
UVICORN := $(VENV)/bin/uvicorn
STREAMLIT := $(VENV)/bin/streamlit

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ── Setup ──────────────────────────────────────────────────────────────────────

install:  ## Create venv and install all dependencies
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "✅ Installation complete. Copy .env.example to .env and configure."

dev: install  ## Set up development environment
	cp -n .env.example .env || true
	mkdir -p uploads
	@echo "✅ Dev environment ready. Run 'make backend' to start the server."

# ── Running ────────────────────────────────────────────────────────────────────

backend:  ## Start FastAPI backend (dev mode with reload)
	$(UVICORN) backend.main:app --host 0.0.0.0 --port 8000 --reload

frontend:  ## Start Streamlit frontend
	$(STREAMLIT) run frontend/streamlit_app.py --server.port 8501

# ── Database ───────────────────────────────────────────────────────────────────

migrate:  ## Run Alembic migrations
	$(VENV)/bin/alembic upgrade head

migrate-create:  ## Create a new migration (usage: make migrate-create MSG="add users")
	$(VENV)/bin/alembic revision --autogenerate -m "$(MSG)"

migrate-down:  ## Rollback one migration
	$(VENV)/bin/alembic downgrade -1

migrate-history:  ## Show migration history
	$(VENV)/bin/alembic history --verbose

seed:  ## Seed database with sample workflow templates
	$(VENV)/bin/python scripts/seed_db.py

# ── Testing ────────────────────────────────────────────────────────────────────

test:  ## Run full test suite
	$(PYTEST) tests/ -v --tb=short

test-unit:  ## Run unit tests only
	$(PYTEST) tests/unit/ -v --tb=short

test-integration:  ## Run integration tests only
	$(PYTEST) tests/integration/ -v --tb=short

test-cov:  ## Run tests with coverage report
	$(PYTEST) tests/ --cov=backend --cov-report=html --cov-report=term-missing

# ── Code Quality ───────────────────────────────────────────────────────────────

lint:  ## Run ruff linter
	$(VENV)/bin/ruff check backend/ tests/

format:  ## Format code with ruff
	$(VENV)/bin/ruff format backend/ tests/

typecheck:  ## Run mypy type checker
	$(VENV)/bin/mypy backend/ --ignore-missing-imports

# ── Docker ────────────────────────────────────────────────────────────────────

docker-up:  ## Start all services with Docker Compose
	docker compose up -d --build
	@echo "✅ Services running:"
	@echo "   Backend:  http://localhost:8000"
	@echo "   Frontend: http://localhost:8501"
	@echo "   API Docs: http://localhost:8000/docs"

docker-down:  ## Stop all Docker services
	docker compose down

docker-logs:  ## Tail Docker logs
	docker compose logs -f

docker-ps:  ## Show running containers
	docker compose ps

# ── Cleanup ────────────────────────────────────────────────────────────────────

clean:  ## Remove build artifacts and cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	rm -f .coverage coverage.xml
	@echo "✅ Cleaned"

zip: clean  ## Build production ZIP package
	cd /home/claude && zip -r autonomous-agent-platform.zip autonomous-agent-platform/ \
	  --exclude "*/\.*" \
	  --exclude "*/__pycache__/*" \
	  --exclude "*/\*.pyc" \
	  --exclude "*/.venv/*" \
	  --exclude "*/venv/*" \
	  --exclude "*/uploads/*" \
	  --exclude "*/.pytest_cache/*"
	@echo "✅ Package: /home/claude/autonomous-agent-platform.zip"
