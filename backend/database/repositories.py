"""
Repository pattern for database operations.
Provides type-safe CRUD operations for all models.
"""
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Type, TypeVar

from sqlalchemy import select, update, delete, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.database.models import (
    User, AgentConfig, Task, Document, Feedback,
    AgentEvaluation, WorkflowTemplate, TaskStatus, Base
)
from backend.core.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=Base)


class BaseRepository:
    """Generic repository with basic CRUD operations."""

    def __init__(self, model: Type[T], db: AsyncSession):
        self.model = model
        self.db = db

    async def create(self, **kwargs) -> T:
        instance = self.model(**kwargs)
        self.db.add(instance)
        await self.db.flush()
        await self.db.refresh(instance)
        return instance

    async def get_by_id(self, id: str) -> Optional[T]:
        result = await self.db.execute(
            select(self.model).where(self.model.id == id)
        )
        return result.scalar_one_or_none()

    async def get_all(self, limit: int = 100, offset: int = 0) -> List[T]:
        result = await self.db.execute(
            select(self.model).limit(limit).offset(offset)
        )
        return list(result.scalars().all())

    async def update(self, id: str, **kwargs) -> Optional[T]:
        await self.db.execute(
            update(self.model).where(self.model.id == id).values(**kwargs)
        )
        return await self.get_by_id(id)

    async def delete(self, id: str) -> bool:
        result = await self.db.execute(
            delete(self.model).where(self.model.id == id)
        )
        return result.rowcount > 0

    async def count(self) -> int:
        result = await self.db.execute(
            select(func.count()).select_from(self.model)
        )
        return result.scalar_one()


class UserRepository(BaseRepository):
    def __init__(self, db: AsyncSession):
        super().__init__(User, db)

    async def get_by_username(self, username: str) -> Optional[User]:
        result = await self.db.execute(
            select(User).where(User.username == username)
        )
        return result.scalar_one_or_none()

    async def get_by_email(self, email: str) -> Optional[User]:
        result = await self.db.execute(
            select(User).where(User.email == email)
        )
        return result.scalar_one_or_none()

    async def get_by_api_key(self, api_key: str) -> Optional[User]:
        result = await self.db.execute(
            select(User).where(User.api_key == api_key)
        )
        return result.scalar_one_or_none()


class TaskRepository(BaseRepository):
    def __init__(self, db: AsyncSession):
        super().__init__(Task, db)

    async def get_user_tasks(
        self,
        user_id: str,
        limit: int = 50,
        offset: int = 0,
        status: Optional[TaskStatus] = None,
    ) -> List[Task]:
        query = select(Task).where(Task.user_id == user_id)
        if status:
            query = query.where(Task.status == status)
        query = query.order_by(Task.created_at.desc()).limit(limit).offset(offset)
        result = await self.db.execute(query)
        return list(result.scalars().all())

    async def update_status(
        self,
        task_id: str,
        status: TaskStatus,
        result: Optional[str] = None,
        error: Optional[str] = None,
    ) -> Optional[Task]:
        updates: Dict[str, Any] = {"status": status}
        if status == TaskStatus.RUNNING:
            updates["started_at"] = datetime.now(timezone.utc)
        elif status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
            now = datetime.now(timezone.utc)
            updates["completed_at"] = now
        if result is not None:
            updates["result"] = result
        if error is not None:
            updates["error"] = error
        return await self.update(task_id, **updates)

    async def update_steps(self, task_id: str, steps: List[Dict]) -> Optional[Task]:
        return await self.update(task_id, steps=steps)

    async def update_token_usage(
        self,
        task_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost: float,
    ) -> Optional[Task]:
        return await self.update(
            task_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost=estimated_cost,
        )

    async def get_analytics(self, user_id: str) -> Dict[str, Any]:
        """Get token usage and cost analytics for a user."""
        result = await self.db.execute(
            select(
                func.count(Task.id).label("total_tasks"),
                func.sum(Task.total_tokens).label("total_tokens"),
                func.sum(Task.estimated_cost).label("total_cost"),
                func.avg(Task.execution_time_ms).label("avg_execution_ms"),
            ).where(Task.user_id == user_id)
        )
        row = result.fetchone()
        return {
            "total_tasks": row.total_tasks or 0,
            "total_tokens": row.total_tokens or 0,
            "total_cost": float(row.total_cost or 0),
            "avg_execution_ms": float(row.avg_execution_ms or 0),
        }


class AgentRepository(BaseRepository):
    def __init__(self, db: AsyncSession):
        super().__init__(AgentConfig, db)

    async def get_user_agents(self, user_id: str) -> List[AgentConfig]:
        result = await self.db.execute(
            select(AgentConfig)
            .where(AgentConfig.user_id == user_id, AgentConfig.is_active == True)
            .order_by(AgentConfig.created_at.desc())
        )
        return list(result.scalars().all())


class DocumentRepository(BaseRepository):
    def __init__(self, db: AsyncSession):
        super().__init__(Document, db)

    async def get_user_documents(self, user_id: str) -> List[Document]:
        result = await self.db.execute(
            select(Document)
            .where(Document.user_id == user_id)
            .order_by(Document.created_at.desc())
        )
        return list(result.scalars().all())


class FeedbackRepository(BaseRepository):
    def __init__(self, db: AsyncSession):
        super().__init__(Feedback, db)

    async def get_task_feedback(self, task_id: str) -> List[Feedback]:
        result = await self.db.execute(
            select(Feedback).where(Feedback.task_id == task_id)
        )
        return list(result.scalars().all())


class WorkflowTemplateRepository(BaseRepository):
    def __init__(self, db: AsyncSession):
        super().__init__(WorkflowTemplate, db)

    async def get_active_templates(self) -> List[WorkflowTemplate]:
        result = await self.db.execute(
            select(WorkflowTemplate).where(WorkflowTemplate.is_active == True)
        )
        return list(result.scalars().all())

    async def get_by_name(self, name: str) -> Optional[WorkflowTemplate]:
        result = await self.db.execute(
            select(WorkflowTemplate).where(WorkflowTemplate.name == name)
        )
        return result.scalar_one_or_none()
