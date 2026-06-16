"""
LangGraph state definitions for the multi-agent system.
All agents share a common AgentState that flows through the graph.
"""
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Shared state passed between all nodes in the LangGraph.

    Fields flow through the entire execution pipeline from
    Planner → Executor → Tools → Reflection → Final Answer.
    """
    # Conversation messages (append-only via add_messages reducer)
    messages: Annotated[List[BaseMessage], add_messages]

    # User goal (set once at the start)
    goal: str

    # Current plan: list of task dicts with 'task', 'status', 'result'
    plan: List[Dict[str, Any]]

    # Current task being executed
    current_task: Optional[str]

    # Task execution index
    task_index: int

    # Accumulated results from all completed tasks
    results: List[str]

    # Tools invoked during this run
    tools_used: List[str]

    # Reflection/critique from the Reviewer agent
    reflection: Optional[str]

    # Whether the agent should re-plan
    needs_replan: bool

    # Final compiled answer
    final_answer: Optional[str]

    # Execution metadata
    iteration_count: int
    max_iterations: int

    # Error tracking
    errors: List[str]

    # Arbitrary agent-level context
    context: Dict[str, Any]
