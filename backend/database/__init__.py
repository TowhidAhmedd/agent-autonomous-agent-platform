"""Database module for the Autonomous Agent Platform."""
from backend.database.models import (
    Base, User, AgentConfig, Task, Document,
    Feedback, AgentEvaluation, WorkflowTemplate,
    TaskStatus, AgentRole, FeedbackType,
)
from backend.database.session import (
    engine, AsyncSessionLocal, get_db, get_db_context,
    create_tables, drop_tables, check_db_connection,
)
from backend.database.repositories import (
    UserRepository, TaskRepository, AgentRepository,
    DocumentRepository, FeedbackRepository, WorkflowTemplateRepository,
)

__all__ = [
    "Base", "User", "AgentConfig", "Task", "Document",
    "Feedback", "AgentEvaluation", "WorkflowTemplate",
    "TaskStatus", "AgentRole", "FeedbackType",
    "engine", "AsyncSessionLocal", "get_db", "get_db_context",
    "create_tables", "drop_tables", "check_db_connection",
    "UserRepository", "TaskRepository", "AgentRepository",
    "DocumentRepository", "FeedbackRepository", "WorkflowTemplateRepository",
]
