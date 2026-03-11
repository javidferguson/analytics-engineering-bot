# ─────────────────────────────────────────────────────────────────────────────
# ONA — Data Engineering Agent
# Usage: make <target>
# ─────────────────────────────────────────────────────────────────────────────

COMPOSE      = docker compose
COMPOSE_DEV  = docker compose -f docker-compose.yml -f docker-compose.override.yml

.PHONY: help setup up down logs ps build clean hash-password tunnel-langfuse tunnel-mlflow

help:
	@echo "ONA Agent — available commands:"
	@echo ""
	@echo "  make setup           Copy .env.example to .env (edit before running)"
	@echo "  make build           Build all Docker images"
	@echo "  make up              Start all services (production mode)"
	@echo "  make dev             Start all services with dev overrides (hot reload + debug ports)"
	@echo "  make down            Stop and remove containers"
	@echo "  make logs            Follow logs from all services"
	@echo "  make ps              Show running services"
	@echo "  make clean           Remove all containers, volumes, and images"
	@echo "  make hash-password   Generate a password hash for CHAINLIT_USERS"
	@echo "  make tunnel-langfuse Open SSH tunnel to LangFuse UI on localhost:3000"
	@echo "  make tunnel-mlflow   Open SSH tunnel to MLFlow UI on localhost:5000"

setup:
	@if [ ! -f .env ]; then cp .env.example .env && echo "Created .env — fill in your values before running 'make up'"; else echo ".env already exists"; fi

build:
	$(COMPOSE) build

up: build
	$(COMPOSE) up -d
	@echo ""
	@echo "ONA is running!"
	@echo "  Chat UI:  http://localhost:8000"
	@echo ""
	@echo "Internal UIs (use SSH tunnel or 'make dev' for local access):"
	@echo "  LangFuse: http://localhost:3000 (via tunnel)"
	@echo "  MLFlow:   http://localhost:5000 (via tunnel)"

dev: build
	$(COMPOSE_DEV) up -d
	@echo ""
	@echo "ONA (dev mode) is running!"
	@echo "  Chat UI:    http://localhost:8000"
	@echo "  LangFuse:   http://localhost:3000"
	@echo "  MLFlow:     http://localhost:5000"
	@echo "  PostgreSQL: localhost:5432"

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f

ps:
	$(COMPOSE) ps

clean:
	$(COMPOSE) down -v --rmi local

hash-password:
	@read -p "Enter password to hash: " pw; \
	python3 -c "import hashlib, sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest())" "$$pw"

tunnel-langfuse:
	@echo "Opening SSH tunnel to LangFuse (localhost:3000)..."
	@echo "Adjust the SSH target to match your server."
	ssh -L 3000:localhost:3000 your-server-host -N

tunnel-mlflow:
	@echo "Opening SSH tunnel to MLFlow (localhost:5000)..."
	ssh -L 5000:localhost:5000 your-server-host -N
