# API Reference

Base URL: `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

All protected endpoints require: `Authorization: Bearer <token>`

---

## Authentication

### POST /api/auth/register
Register a new user account.

**Request**
```json
{
  "username": "alice",
  "email": "alice@example.com",
  "password": "SecurePass123!"
}
```

**Response** `201 Created`
```json
{
  "id": "uuid",
  "username": "alice",
  "email": "alice@example.com",
  "is_active": true,
  "api_key": "aap_...",
  "created_at": "2025-01-01T00:00:00Z"
}
```

---

### POST /api/auth/login
Authenticate and get a JWT token.

**Request**
```json
{ "username": "alice", "password": "SecurePass123!" }
```

**Response** `200 OK`
```json
{
  "access_token": "eyJ...",
  "token_type": "bearer",
  "user_id": "uuid",
  "username": "alice",
  "expires_in": 86400
}
```

---

### GET /api/auth/me
Get current user profile. **Auth required.**

---

### POST /api/auth/api-key/rotate
Generate a new API key. **Auth required.**

---

## Agent Execution

### POST /api/agent/run
Run an autonomous agent task. **Auth required.**

**Request**
```json
{
  "goal": "Research the latest advances in transformer models and summarize key findings",
  "agent_id": null,
  "use_rag": false,
  "model": "gpt-4-turbo-preview",
  "temperature": 0.7,
  "max_iterations": 3
}
```

**Response** `200 OK`
```json
{
  "task_id": "uuid",
  "final_answer": "The latest advances in transformer models include...",
  "plan": [
    {"id": 1, "task": "Search for recent papers", "status": "completed", "result": "..."}
  ],
  "steps": [
    {"step": 1, "type": "AIMessage", "content": "Plan created..."}
  ],
  "tools_used": ["web_search"],
  "errors": [],
  "token_usage": {"prompt": 1200, "completion": 800, "total": 2000},
  "estimated_cost": 0.02,
  "execution_time_ms": 4500,
  "status": "completed"
}
```

---

### GET /api/tasks/history
Get task execution history. **Auth required.**

Query params: `limit` (1-100), `offset`, `status` (pending/running/completed/failed/cancelled)

---

### GET /api/tasks/{task_id}
Get a specific task. **Auth required.**

---

### POST /api/feedback
Submit feedback for a task (👍/👎). **Auth required.**

```json
{
  "task_id": "uuid",
  "feedback_type": "positive",
  "comment": "Great answer!",
  "score": 5.0
}
```

---

### POST /api/evaluate
Run automated evaluation on a completed task. **Auth required.**

```json
{ "task_id": "uuid", "expected_answer": "Optional ground truth" }
```

**Response**
```json
{
  "task_id": "uuid",
  "goal": "...",
  "scores": {
    "accuracy": 8.5,
    "tool_selection": 9.0,
    "response_quality": 8.0,
    "overall": 8.5
  },
  "grade": "B",
  "passed": true
}
```

---

### GET /api/analytics
Get token usage and cost analytics. **Auth required.**

---

## Agent Management

### GET /api/agents
List all agents. **Auth required.**

### POST /api/agents
Create an agent. **Auth required.**

```json
{
  "name": "My Researcher",
  "role": "researcher",
  "description": "Specializes in web research",
  "tools": ["web_search", "web_fetch"],
  "model": "gpt-4-turbo-preview",
  "temperature": 0.5,
  "system_prompt": "You are a thorough research specialist...",
  "max_iterations": 5
}
```

Roles: `planner` | `researcher` | `coder` | `reviewer` | `memory` | `general`

### GET /api/agents/{agent_id}
Get agent details. **Auth required.**

### PUT /api/agents/{agent_id}
Update agent. **Auth required.**

### DELETE /api/agents/{agent_id}
Delete agent. **Auth required.**

### GET /api/agents/tools/available
List all registered tools. **Auth required.**

---

## Documents (RAG)

### POST /api/documents/upload
Upload and index a document. **Auth required.**

Multipart form upload. Supported: `.pdf`, `.txt`, `.md`, `.docx`. Max 50MB.

**Response** `201 Created`
```json
{
  "id": "uuid",
  "original_filename": "report.pdf",
  "file_type": "pdf",
  "file_size": 102400,
  "chunk_count": 42,
  "is_indexed": true,
  "created_at": "..."
}
```

### GET /api/documents
List indexed documents. **Auth required.**

### GET /api/documents/{document_id}
Get document details. **Auth required.**

### DELETE /api/documents/{document_id}
Delete document and remove from vector store. **Auth required.**

### POST /api/documents/query
Query the knowledge base. **Auth required.**

```json
{ "query": "What does the document say about pricing?", "top_k": 5 }
```

---

## Health

### GET /health
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "database": true,
  "services": {
    "llm": "openai",
    "vector_store": "pinecone",
    "tracing": "none"
  }
}
```

---

## Error Responses

| Status | Meaning |
|---|---|
| 400 | Bad request / validation error |
| 401 | Invalid or expired token |
| 403 | No auth header provided |
| 404 | Resource not found |
| 409 | Conflict (duplicate username/email) |
| 413 | File too large |
| 415 | Unsupported file type |
| 422 | Pydantic validation failure |
| 429 | Rate limit exceeded |
| 500 | Internal server error |

All error responses: `{ "detail": "Human-readable message" }`
