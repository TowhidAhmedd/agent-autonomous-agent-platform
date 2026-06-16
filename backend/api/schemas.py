"""
Pydantic request/response schemas for all API endpoints.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, EmailStr, Field, field_validator


# ── Auth ──────────────────────────────────────────────────────────────────────

class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, pattern=r"^[a-zA-Z0-9_-]+$")
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class UserLoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    username: str
    expires_in: int


class UserResponse(BaseModel):
    id: str
    username: str
    email: str
    is_active: bool
    api_key: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Agent ──────────────────────────────────────────────────────────────────────

class AgentCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    role: str = Field(default="general")
    description: Optional[str] = Field(None, max_length=500)
    system_prompt: Optional[str] = Field(None, max_length=4000)
    tools: List[str] = Field(default_factory=list)
    model: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_iterations: int = Field(default=10, ge=1, le=20)

    @field_validator("role")
    @classmethod
    def validate_role(cls, v):
        allowed = {"planner", "researcher", "coder", "reviewer", "memory", "general"}
        if v not in allowed:
            raise ValueError(f"role must be one of {allowed}")
        return v


class AgentResponse(BaseModel):
    id: str
    name: str
    role: str
    description: Optional[str]
    tools: List[str]
    model: Optional[str]
    temperature: float
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Task / Agent Run ───────────────────────────────────────────────────────────

class AgentRunRequest(BaseModel):
    goal: str = Field(..., min_length=3, max_length=10000)
    agent_id: Optional[str] = None
    use_rag: bool = False
    model: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_iterations: int = Field(default=3, ge=1, le=10)


class TaskStep(BaseModel):
    step: int
    type: str
    content: str


class TokenUsage(BaseModel):
    prompt: int
    completion: int
    total: int


class AgentRunResponse(BaseModel):
    task_id: str
    final_answer: str
    plan: List[Dict[str, Any]]
    steps: List[Dict[str, Any]]
    tools_used: List[str]
    errors: List[str]
    token_usage: TokenUsage
    estimated_cost: float
    execution_time_ms: int
    status: str


class TaskResponse(BaseModel):
    id: str
    title: str
    goal: str
    status: str
    result: Optional[str]
    error: Optional[str]
    steps: List[Dict[str, Any]]
    tools_used: List[str]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost: float
    execution_time_ms: Optional[int]
    created_at: datetime
    completed_at: Optional[datetime]

    model_config = {"from_attributes": True}


# ── Document / RAG ─────────────────────────────────────────────────────────────

class DocumentResponse(BaseModel):
    id: str
    filename: str
    original_filename: str
    file_type: str
    file_size: int
    content_preview: Optional[str]
    chunk_count: int
    is_indexed: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: Optional[str] = None


class RAGQueryResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    total_results: int


# ── Feedback ──────────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    task_id: str
    feedback_type: str = Field(..., pattern=r"^(positive|negative)$")
    comment: Optional[str] = Field(None, max_length=1000)
    score: Optional[float] = Field(None, ge=1.0, le=5.0)


class FeedbackResponse(BaseModel):
    id: str
    task_id: str
    feedback_type: str
    comment: Optional[str]
    score: Optional[float]
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Analytics ─────────────────────────────────────────────────────────────────

class AnalyticsResponse(BaseModel):
    total_tasks: int
    total_tokens: int
    total_cost: float
    avg_execution_ms: float
    tasks_by_status: Dict[str, int]


# ── Evaluation ────────────────────────────────────────────────────────────────

class EvaluationRequest(BaseModel):
    task_id: str
    expected_answer: Optional[str] = None


class EvaluationResponse(BaseModel):
    task_id: str
    goal: str
    scores: Dict[str, float]
    tools_used: List[str]
    grade: str
    passed: bool


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    database: bool
    services: Dict[str, str]
