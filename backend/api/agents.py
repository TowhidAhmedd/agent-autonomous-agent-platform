"""
Agent configuration CRUD API endpoints.
"""
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.schemas import AgentCreateRequest, AgentResponse
from backend.core.security import get_current_user, TokenData
from backend.core.logging import get_logger
from backend.database.session import get_db
from backend.database.models import AgentRole
from backend.database.repositories import AgentRepository
from backend.tools.base import ToolRegistry

logger = get_logger(__name__)
router = APIRouter(prefix="/api/agents", tags=["Agents"])


@router.get("", response_model=List[AgentResponse])
async def list_agents(
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List all agents created by the current user."""
    repo = AgentRepository(db)
    agents = await repo.get_user_agents(current_user.user_id)
    return agents


@router.post("", response_model=AgentResponse, status_code=status.HTTP_201_CREATED)
async def create_agent(
    request: AgentCreateRequest,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a new agent configuration."""
    repo = AgentRepository(db)

    # Validate tool names
    available_tools = {t["name"] for t in ToolRegistry.list_tools()}
    invalid_tools = [t for t in request.tools if t not in available_tools]
    if invalid_tools:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown tools: {invalid_tools}. Available: {list(available_tools)}",
        )

    agent = await repo.create(
        user_id=current_user.user_id,
        name=request.name,
        role=AgentRole(request.role),
        description=request.description,
        system_prompt=request.system_prompt,
        tools=request.tools,
        model=request.model,
        temperature=request.temperature,
        max_iterations=request.max_iterations,
    )
    logger.info("agent_created", agent_id=agent.id, name=agent.name)
    return agent


@router.get("/{agent_id}", response_model=AgentResponse)
async def get_agent(
    agent_id: str,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get a specific agent configuration."""
    repo = AgentRepository(db)
    agent = await repo.get_by_id(agent_id)

    if not agent:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
    if agent.user_id != current_user.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    return agent


@router.put("/{agent_id}", response_model=AgentResponse)
async def update_agent(
    agent_id: str,
    request: AgentCreateRequest,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Update an existing agent configuration."""
    repo = AgentRepository(db)
    agent = await repo.get_by_id(agent_id)

    if not agent:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
    if agent.user_id != current_user.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    updated = await repo.update(
        agent_id,
        name=request.name,
        role=AgentRole(request.role),
        description=request.description,
        system_prompt=request.system_prompt,
        tools=request.tools,
        model=request.model,
        temperature=request.temperature,
        max_iterations=request.max_iterations,
    )
    return updated


@router.delete("/{agent_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_agent(
    agent_id: str,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete an agent configuration."""
    repo = AgentRepository(db)
    agent = await repo.get_by_id(agent_id)

    if not agent:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
    if agent.user_id != current_user.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    await repo.delete(agent_id)


@router.get("/tools/available")
async def list_available_tools(current_user: TokenData = Depends(get_current_user)):
    """List all available tools that can be assigned to agents."""
    return {"tools": ToolRegistry.list_tools()}
