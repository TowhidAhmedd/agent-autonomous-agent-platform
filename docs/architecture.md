# Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit Dashboard                     │
│  Chat │ Agent Manager │ Knowledge Base │ History │ Analytics│
└───────────────────────┬─────────────────────────────────────┘
                        │ HTTP (REST)
┌───────────────────────▼─────────────────────────────────────┐
│                    FastAPI Backend                          │
│   /api/auth   /api/agent   /api/agents   /api/documents    │
│                                                             │
│   JWT Auth ── Rate Limiting ── CORS ── Error Handling      │
└──────┬────────────────┬─────────────────┬───────────────────┘
       │                │                 │
┌──────▼───┐   ┌────────▼────────┐  ┌────▼───────────────────┐
│PostgreSQL│   │  LangGraph DAG  │  │   Pinecone Vector DB   │
│  SQLAlch │   │                 │  │                        │
│          │   │  Planner Agent  │  │   RAG Pipeline         │
│  Users   │   │      ↓          │  │   Embeddings           │
│  Tasks   │   │  Task Router    │  │   Retrieval            │
│  Agents  │   │      ↓          │  └────────────────────────┘
│  Docs    │   │  Executor Agent │
│  Feedback│   │      ↓          │  ┌────────────────────────┐
└──────────┘   │  Reflection     │  │    Tool Layer          │
               │      ↓          │  │                        │
               │  Final Answer   │  │  calculator            │
               └────────┬────────┘  │  web_search            │
                        │           │  web_fetch             │
                        │           │  file_reader           │
               ┌────────▼────────┐  │  pdf_parser            │
               │   LLM Providers │  │  python_sandbox        │
               │                 │  │  database_query        │
               │  OpenAI GPT-4   │  └────────────────────────┘
               │  Groq Mixtral   │
               └─────────────────┘
```

## Agent Execution Flow

```
User Goal
    │
    ▼
[Planner Agent]
  - Breaks goal into 2-5 subtasks
  - Assigns tool suggestions
  - Outputs: plan[] + reasoning
    │
    ▼
[Task Router]
  - Iterates through plan tasks
  - Routes to Executor per task
    │
    ▼
[Executor Agent]  ◄──────────────────┐
  - Selects best tool via LLM        │
  - Calls tool with parameters       │
  - Handles tool output              │
    │                                │
    ▼                                │
[Task Router]                        │
  - More tasks? ──────────────────── ┘
  - Done → Reflection
    │
    ▼
[Reflection Agent]
  - Reviews all results quality
  - Scores completeness (high/medium/low)
  - Decides: re-plan? or finalize?
    │
    ├── needs_replan=True ──► [Planner Agent] (max 3 iterations)
    │
    └── needs_replan=False ──► [Final Answer]
                                  │
                                  ▼
                            [Response Synthesis]
                            - Combines all results
                            - Formats final answer
                            - Returns to user
```

## Memory Architecture

```
┌─────────────────────────────────────────┐
│              AgentMemory                │
│                                         │
│  ┌─────────────────────────────────┐   │
│  │       Short-Term Memory         │   │
│  │  (per session, in-memory)       │   │
│  │                                 │   │
│  │  messages[]  ← conversation     │   │
│  │  context{}   ← session vars     │   │
│  └─────────────────────────────────┘   │
│                                         │
│  ┌─────────────────────────────────┐   │
│  │       Long-Term Memory          │   │
│  │  (cross-session, Pinecone)      │   │
│  │                                 │   │
│  │  store(text) → embed → upsert   │   │
│  │  retrieve(query) → search →     │   │
│  │    semantic matches             │   │
│  └─────────────────────────────────┘   │
└─────────────────────────────────────────┘
```

## RAG Pipeline

```
Document Upload (PDF/TXT/MD/DOCX)
    │
    ▼
Text Extraction (pypdf / plain read / docx)
    │
    ▼
Chunking (RecursiveCharacterTextSplitter)
  chunk_size=1000, overlap=200
    │
    ▼
Embedding (OpenAI text-embedding-3-small, 1536-dim)
    │
    ▼
Pinecone Upsert (namespace=user_{id}, batches of 100)
    │
    ▼
Retrieval at query time:
  query → embed → cosine similarity → top-k chunks
    │
    ▼
Injected into agent goal context
```

## Database Schema

```
users ──────────────────────────────────────────────┐
  id, username, email, hashed_password               │
  is_active, api_key, created_at                     │
       │                                             │
       ├── agent_configs                             │
       │     id, user_id(FK), name, role             │
       │     system_prompt, tools[], model           │
       │     temperature, max_iterations             │
       │                                             │
       ├── tasks ───────────────────────────────┐   │
       │     id, user_id(FK), agent_id(FK)      │   │
       │     goal, status, result, steps[]      │   │
       │     tools_used[], token counts, cost   │   │
       │     timing fields                      │   │
       │                                        │   │
       │     └── feedback                       │   │
       │           task_id(FK), user_id(FK)     │   │
       │           type, comment, score         │   │
       │                                        │   │
       │     └── agent_evaluations              │   │
       │           task_id(FK), scores{}        │   │
       │                                        │   │
       └── documents                            │   │
             id, user_id(FK), filename          │   │
             file_type, chunk_count             │   │
             pinecone_namespace, is_indexed     │   │
                                                │   │
workflow_templates (global) ────────────────────┘   │
  name, description, template_type, steps[]         │
```

## Security Model

- **Authentication**: JWT Bearer tokens (HS256, configurable expiry)
- **Authorization**: All endpoints require valid JWT; resource isolation by user_id
- **API Keys**: Per-user API keys for programmatic access, rotatable
- **Rate Limiting**: SlowAPI — 60 req/min globally, 10 req/min for auth
- **Input Validation**: Pydantic v2 on all request bodies
- **Tool Sandbox**: Python execution restricted (no os/sys/network access)
- **File Security**: Extension allowlist, size limits, path traversal prevention
- **DB Queries**: SQLAlchemy ORM (parameterized) + SELECT-only tool restriction

## Technology Choices

| Layer | Technology | Why |
|---|---|---|
| API Framework | FastAPI | Async-native, OpenAPI auto-docs, Pydantic v2 |
| Agent Orchestration | LangGraph 0.3 | Stateful DAG, conditional routing, cycles |
| LLM | OpenAI GPT-4 / Groq | Switchable provider via factory |
| Vector DB | Pinecone | Managed, serverless, fast cosine search |
| Database | PostgreSQL + SQLAlchemy 2 | ACID, async ORM, type-safe queries |
| Memory | In-process + Pinecone | Fast short-term, persistent long-term |
| Frontend | Streamlit | Rapid prototyping, Python-native |
| Observability | LangSmith | Trace agents, token usage, latency |
| Containerization | Docker + Compose | Reproducible, cloud-ready |
