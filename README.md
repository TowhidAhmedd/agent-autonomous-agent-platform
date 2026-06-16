# 🤖 Autonomous Agent Platform

A production-grade autonomous AI agent platform demonstrating **Mid-to-Senior GenAI Engineer** skills. Built from scratch with LangGraph multi-agent orchestration, RAG pipeline, long-term memory, tool execution, JWT auth, and full observability.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Multi-Agent System** | Planner → Executor → Reflection → Final Answer via LangGraph DAG |
| **Specialized Agents** | Planner, Researcher, Coder, Reviewer, Memory agents |
| **Tool System** | Calculator, Web Search, Web Fetch, File Reader, PDF Parser, Python Sandbox, DB Query |
| **RAG Pipeline** | PDF/TXT/MD/DOCX upload → chunk → embed → Pinecone → retrieval |
| **Memory** | Short-term (session) + Long-term (Pinecone semantic search) |
| **LLM Switching** | OpenAI GPT-4 / Groq Mixtral — configurable per-request |
| **Observability** | LangSmith tracing, token usage tracking, cost estimation |
| **Auth & Security** | JWT tokens, API keys, rate limiting, input validation |
| **Human Feedback** | 👍/👎 per task, score-based feedback loop |
| **Agent Evaluation** | Automated accuracy, tool selection & quality scoring |
| **Workflow Templates** | Pre-built: Research, Coding, Data Analysis |
| **Streamlit Dashboard** | Chat, Agent Manager, Knowledge Base, History, Analytics |
| **Docker Ready** | Compose stack: FastAPI + Streamlit + PostgreSQL + Redis + Nginx |

---

## 🏗️ Architecture

```
User → Streamlit UI → FastAPI → LangGraph Agent → Tools / Pinecone / LLM
                             ↕
                       PostgreSQL (tasks, agents, users, documents, feedback)
```

See [`docs/architecture.md`](docs/architecture.md) for full diagrams.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- PostgreSQL 14+ (or Docker)
- API Keys: OpenAI **or** Groq (required), Pinecone (optional), LangSmith (optional)

### 1. Clone and install

```bash
git clone <repo-url>
cd autonomous-agent-platform
make dev          # creates .venv, installs deps, copies .env.example → .env
```

### 2. Configure environment

Edit `.env`:

```bash
# Required
SECRET_KEY=your-random-secret-key-at-least-32-chars
DATABASE_URL=postgresql+asyncpg://postgres:password@localhost:5432/agent_platform
OPENAI_API_KEY=sk-...

# Optional but recommended
PINECONE_API_KEY=...
PINECONE_ENVIRONMENT=us-east-1
LANGCHAIN_API_KEY=...        # for LangSmith tracing
GROQ_API_KEY=...             # alternative LLM provider
```

### 3. Create database & run migrations

```bash
createdb agent_platform       # PostgreSQL
make migrate                  # runs Alembic migrations
make seed                     # seeds workflow templates
```

### 4. Run

```bash
# Terminal 1 — Backend
make backend
# → http://localhost:8000  (API + Swagger at /docs)

# Terminal 2 — Frontend
make frontend
# → http://localhost:8501
```

---

## 🐳 Docker Deployment

```bash
# Copy and configure environment
cp .env.example .env
# Edit .env with your API keys

# Start everything
make docker-up

# Services:
#   Backend API:  http://localhost:8000
#   Frontend:     http://localhost:8501
#   API Docs:     http://localhost:8000/docs
```

The Docker stack includes: FastAPI backend, Streamlit frontend, PostgreSQL 16, Redis 7.

---

## 🧪 Testing

```bash
make test            # full suite (79 tests)
make test-unit       # core, tools, memory, RAG unit tests
make test-integration # API endpoint integration tests
make test-cov        # with HTML coverage report
```

Tests use an in-memory SQLite database — no external services needed.

---

## 📁 Project Structure

```
autonomous-agent-platform/
│
├── backend/
│   ├── agents/
│   │   ├── specialized.py    # Planner, Researcher, Coder, Reviewer, Memory agents
│   │   ├── runtime.py        # AgentRuntime — full task lifecycle management
│   │   └── evaluation.py     # AgentEvaluator + workflow templates
│   │
│   ├── langgraph/
│   │   ├── state.py          # AgentState TypedDict for the graph
│   │   └── workflow.py       # LangGraph DAG: nodes, routing, graph builder
│   │
│   ├── tools/
│   │   ├── base.py           # BaseTool + ToolRegistry
│   │   └── implementations.py # Calculator, WebSearch, WebFetch, FilReader,
│   │                           # PDFParser, PythonSandbox, DatabaseQuery
│   │
│   ├── memory/
│   │   └── memory.py         # ShortTermMemory, LongTermMemory, AgentMemory
│   │
│   ├── rag/
│   │   └── pipeline.py       # RAGPipeline: extract, chunk, embed, store, retrieve
│   │
│   ├── database/
│   │   ├── models.py         # SQLAlchemy ORM models
│   │   ├── session.py        # Async engine, session factory
│   │   └── repositories.py   # Repository pattern CRUD
│   │
│   ├── api/
│   │   ├── auth.py           # Register, login, me, API key rotation
│   │   ├── agent.py          # Run agent, task history, feedback, evaluate, analytics
│   │   ├── agents.py         # Agent CRUD + tool listing
│   │   ├── documents.py      # Document upload, list, delete, RAG query
│   │   └── schemas.py        # All Pydantic request/response models
│   │
│   ├── core/
│   │   ├── config.py         # Settings (Pydantic Settings, .env)
│   │   ├── security.py       # JWT, password hashing, API key generation
│   │   ├── llm.py            # LLM factory (OpenAI/Groq switching)
│   │   ├── logging.py        # Structlog configuration
│   │   └── exceptions.py     # Typed exception hierarchy
│   │
│   └── main.py               # FastAPI app, middleware, routers, lifespan
│
├── frontend/
│   └── streamlit_app.py      # 5-page Streamlit dashboard
│
├── alembic/                  # Database migration scripts
│   ├── versions/
│   │   └── 0001_initial_schema.py
│   ├── env.py
│   └── script.py.mako
│
├── tests/
│   ├── unit/
│   │   ├── test_core.py      # Config, security, exceptions (17 tests)
│   │   ├── test_tools.py     # Tool registry, calculator, sandbox (16 tests)
│   │   └── test_memory_rag.py # Memory, RAG pipeline (14 tests)
│   │
│   └── integration/
│       └── test_api.py       # Full API endpoint tests (32 tests)
│
├── docs/
│   ├── architecture.md       # System diagrams
│   └── api.md                # API reference
│
├── scripts/
│   ├── seed_db.py            # Seed workflow templates
│   └── start.sh              # Production startup script
│
├── docker/
│   └── nginx.conf            # Nginx reverse proxy config
│
├── Dockerfile                # Backend container
├── Dockerfile.frontend       # Frontend container
├── docker-compose.yml        # Full stack orchestration
├── alembic.ini               # Alembic settings
├── requirements.txt          # Pinned Python dependencies
├── pyproject.toml            # pytest config
├── Makefile                  # Dev command shortcuts
└── .env.example              # Environment variable template
```

---

## 🔧 Available Tools

| Tool | Description |
|---|---|
| `calculator` | Safe mathematical expression evaluator (arithmetic, trig, log) |
| `web_search` | DuckDuckGo search returning titles, URLs, and snippets |
| `web_fetch` | Fetches and parses webpage text content |
| `file_reader` | Reads local text files (txt, md, py, json, csv, etc.) |
| `pdf_parser` | Extracts text from PDF files page-by-page |
| `python_sandbox` | Executes Python code in a restricted environment (no I/O) |
| `database_query` | Runs read-only SELECT queries against the application DB |

---

## 🤖 Specialized Agents

| Agent | Role | Default Tools |
|---|---|---|
| **PlannerAgent** | Task decomposition and planning | none |
| **ResearchAgent** | Web research and synthesis | web_search, web_fetch |
| **CodingAgent** | Code generation, explanation, debugging | python_sandbox, web_search |
| **ReviewerAgent** | Output quality critique and scoring | none |
| **MemoryAgent** | Knowledge extraction and categorization | none |

---

## 📊 LangGraph Workflow

```
START → Planner → Executor → Router ──(more tasks)──► Executor
                                 └──(done)──► Reflection
                                                  ├── needs_replan=True  → Planner
                                                  └── needs_replan=False → FinalAnswer → END
```

Max iterations: configurable (default 3). Re-planning occurs when the Reflection agent scores quality below threshold.

---

## 🔐 Security

- JWT authentication (HS256, configurable expiry)
- Per-user resource isolation (all queries filter by `user_id`)
- Rate limiting: 60 req/min API, 10 req/min auth endpoints
- Python sandbox: no `os`, `sys`, `subprocess`, or network imports
- SQL tool: SELECT-only with keyword blocklist
- File uploads: extension allowlist + size limit (50MB default)
- Passwords: bcrypt hashing via passlib

---

## 📈 Observability

With LangSmith configured (`LANGCHAIN_API_KEY`):
- Every agent run is traced end-to-end
- Token usage per step
- Tool call latencies
- Error capture with full stack traces

Without LangSmith: token usage is estimated and stored in PostgreSQL.

---

## 🗺️ Roadmap / Future Improvements

- [ ] WebSocket streaming for real-time agent step updates
- [ ] Multi-modal inputs (image understanding)
- [ ] Agent-to-agent delegation (hierarchical multi-agent)
- [ ] Celery task queue for async background execution
- [ ] Plugin system for custom tool registration
- [ ] OAuth2 / SSO integration
- [ ] Fine-tuning feedback loop from collected 👍/👎 data
- [ ] Kubernetes Helm chart

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
