"""
Workflow templates API endpoints.
Provides pre-built workflow templates for common agent tasks.
"""
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.evaluation import WORKFLOW_TEMPLATES
from backend.core.security import get_current_user, TokenData
from backend.core.logging import get_logger
from backend.database.session import get_db
from backend.database.repositories import WorkflowTemplateRepository

logger = get_logger(__name__)
router = APIRouter(prefix="/api/workflows", tags=["Workflows"])


class WorkflowTemplateResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    template_type: str
    steps: list
    config: dict
    is_active: bool

    model_config = {"from_attributes": True}


class BuiltinTemplateResponse(BaseModel):
    key: str
    name: str
    description: str
    template_type: str
    steps: list
    default_tools: list


@router.get("/templates", response_model=List[BuiltinTemplateResponse])
async def list_builtin_templates(
    current_user: TokenData = Depends(get_current_user),
):
    """List all built-in workflow templates."""
    templates = []
    for key, tmpl in WORKFLOW_TEMPLATES.items():
        templates.append(BuiltinTemplateResponse(
            key=key,
            name=tmpl["name"],
            description=tmpl["description"],
            template_type=tmpl["template_type"],
            steps=tmpl["steps"],
            default_tools=tmpl.get("default_tools", []),
        ))
    return templates


@router.get("/templates/{key}", response_model=BuiltinTemplateResponse)
async def get_builtin_template(
    key: str,
    current_user: TokenData = Depends(get_current_user),
):
    """Get a specific built-in workflow template by key."""
    tmpl = WORKFLOW_TEMPLATES.get(key)
    if not tmpl:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Template '{key}' not found. Available: {list(WORKFLOW_TEMPLATES.keys())}",
        )
    return BuiltinTemplateResponse(
        key=key,
        name=tmpl["name"],
        description=tmpl["description"],
        template_type=tmpl["template_type"],
        steps=tmpl["steps"],
        default_tools=tmpl.get("default_tools", []),
    )
