"""
Agent execution API endpoints.
Handles task creation, agent execution, and result retrieval.
"""
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.schemas import (
    AgentRunRequest, AgentRunResponse, TaskResponse,
    FeedbackRequest, FeedbackResponse, EvaluationRequest, EvaluationResponse,
    AnalyticsResponse
)
from backend.agents.runtime import AgentRuntime
from backend.agents.evaluation import AgentEvaluator
from backend.core.security import get_current_user, TokenData
from backend.core.logging import get_logger
from backend.core.exceptions import AgentExecutionError
from backend.database.session import get_db
from backend.database.models import TaskStatus
from backend.database.repositories import TaskRepository, FeedbackRepository

logger = get_logger(__name__)
router = APIRouter(prefix="/api", tags=["Agent"])


@router.post("/agent/run", response_model=AgentRunResponse, status_code=status.HTTP_200_OK)
async def run_agent(
    request: AgentRunRequest,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Execute an autonomous agent task.

    The agent will:
    1. Plan the goal into subtasks
    2. Execute each task (with tool use)
    3. Reflect on quality
    4. Return a synthesized final answer
    """
    task_repo = TaskRepository(db)

    # Create task record
    task = await task_repo.create(
        user_id=current_user.user_id,
        agent_id=request.agent_id,
        title=request.goal[:200],
        goal=request.goal,
        status=TaskStatus.PENDING,
    )

    agent_config = {
        "model": request.model,
        "temperature": request.temperature,
        "max_iterations": request.max_iterations,
    }

    # RAG namespace for this user
    rag_namespace = f"user_{current_user.user_id}" if request.use_rag else None

    try:
        runtime = AgentRuntime(task_repo=task_repo)
        result = await runtime.run(
            task_id=task.id,
            goal=request.goal,
            user_id=current_user.user_id,
            agent_config=agent_config,
            use_rag=request.use_rag,
            rag_namespace=rag_namespace,
        )

        return AgentRunResponse(
            task_id=result["task_id"],
            final_answer=result["final_answer"],
            plan=result["plan"],
            steps=result["steps"],
            tools_used=result["tools_used"],
            errors=result["errors"],
            token_usage=result["token_usage"],
            estimated_cost=result["estimated_cost"],
            execution_time_ms=result["execution_time_ms"],
            status=result["status"],
        )

    except AgentExecutionError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e.message),
        )
    except Exception as e:
        logger.error("agent_run_api_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Agent execution failed unexpectedly",
        )


@router.get("/tasks/history", response_model=List[TaskResponse])
async def get_task_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve task execution history for the current user."""
    task_repo = TaskRepository(db)

    status_enum = None
    if status_filter:
        try:
            status_enum = TaskStatus(status_filter)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status '{status_filter}'",
            )

    tasks = await task_repo.get_user_tasks(
        user_id=current_user.user_id,
        limit=limit,
        offset=offset,
        status=status_enum,
    )
    return tasks


@router.get("/tasks/{task_id}", response_model=TaskResponse)
async def get_task(
    task_id: str,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get details of a specific task."""
    task_repo = TaskRepository(db)
    task = await task_repo.get_by_id(task_id)

    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    if task.user_id != current_user.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    return task


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    request: FeedbackRequest,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Submit positive/negative feedback for a task (Human-in-the-Loop)."""
    task_repo = TaskRepository(db)
    feedback_repo = FeedbackRepository(db)

    # Verify task exists and belongs to user
    task = await task_repo.get_by_id(request.task_id)
    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    if task.user_id != current_user.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    from backend.database.models import FeedbackType
    feedback = await feedback_repo.create(
        user_id=current_user.user_id,
        task_id=request.task_id,
        feedback_type=FeedbackType(request.feedback_type),
        comment=request.comment,
        score=request.score,
    )
    logger.info("feedback_submitted", task_id=request.task_id, type=request.feedback_type)
    return feedback


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_task(
    request: EvaluationRequest,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Run automated evaluation on a completed task."""
    task_repo = TaskRepository(db)
    task = await task_repo.get_by_id(request.task_id)

    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    if task.user_id != current_user.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
    if task.status != TaskStatus.COMPLETED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Task must be completed before evaluation",
        )

    evaluator = AgentEvaluator()
    result = await evaluator.evaluate(
        goal=task.goal,
        response=task.result or "",
        tools_used=task.tools_used or [],
        expected_answer=request.expected_answer,
        task_id=task.id,
    )

    return EvaluationResponse(
        task_id=result["task_id"],
        goal=result["goal"],
        scores=result["scores"],
        tools_used=result["tools_used"],
        grade=result["grade"],
        passed=result["pass"],
    )


@router.get("/analytics", response_model=AnalyticsResponse)
async def get_analytics(
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get token usage and cost analytics for the current user."""
    task_repo = TaskRepository(db)
    analytics = await task_repo.get_analytics(current_user.user_id)

    # Get breakdown by status
    from sqlalchemy import select, func
    from backend.database.models import Task
    result = await db.execute(
        select(Task.status, func.count(Task.id))
        .where(Task.user_id == current_user.user_id)
        .group_by(Task.status)
    )
    status_counts = {row[0].value: row[1] for row in result.fetchall()}

    return AnalyticsResponse(
        total_tasks=analytics["total_tasks"],
        total_tokens=analytics["total_tokens"],
        total_cost=analytics["total_cost"],
        avg_execution_ms=analytics["avg_execution_ms"],
        tasks_by_status=status_counts,
    )
