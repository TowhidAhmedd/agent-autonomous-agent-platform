"""
LangGraph multi-agent workflow.

Architecture:
  User Goal
    → Planner Agent (task decomposition)
    → Task Router
    → Executor Agent (tool selection & execution)
    → Reviewer Agent (quality check)
    → [re-plan if needed | final answer]
"""
import json
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from backend.core.config import settings
from backend.core.llm import get_llm
from backend.core.logging import get_logger
from backend.langgraph.state import AgentState
from backend.tools.base import ToolRegistry

logger = get_logger(__name__)


# ── Node: Planner ─────────────────────────────────────────────────────────────

def planner_node(state: AgentState) -> Dict[str, Any]:
    """
    Decomposes the user goal into a numbered task list.
    Outputs a JSON plan stored in state['plan'].
    """
    llm = get_llm(temperature=0.3)
    available_tools = [t["name"] for t in ToolRegistry.list_tools()]

    system_prompt = f"""You are a strategic Planner Agent. Your job is to decompose the user's
goal into a clear, ordered sequence of tasks that an AI executor can complete.

Available tools: {', '.join(available_tools)}

IMPORTANT: Respond ONLY with valid JSON — no markdown, no prose — in this exact format:
{{
  "tasks": [
    {{"id": 1, "task": "Clear description of task 1", "suggested_tool": "tool_name_or_none"}},
    {{"id": 2, "task": "Clear description of task 2", "suggested_tool": "tool_name_or_none"}}
  ],
  "reasoning": "Brief explanation of the plan"
}}

Keep the plan concise: 2-5 tasks maximum."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Goal: {state['goal']}"),
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    try:
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        plan_data = json.loads(content.strip())
        tasks = plan_data.get("tasks", [])
        reasoning = plan_data.get("reasoning", "")
    except (json.JSONDecodeError, KeyError):
        logger.warning("planner_json_parse_failed", content=content[:200])
        tasks = [{"id": 1, "task": state["goal"], "suggested_tool": None}]
        reasoning = "Fallback: execute goal directly."

    plan = [
        {
            "id": t.get("id", i + 1),
            "task": t.get("task", ""),
            "suggested_tool": t.get("suggested_tool"),
            "status": "pending",
            "result": None,
        }
        for i, t in enumerate(tasks)
    ]

    logger.info("planner_output", task_count=len(plan))
    return {
        "plan": plan,
        "task_index": 0,
        "current_task": plan[0]["task"] if plan else state["goal"],
        "needs_replan": False,
        "results": [],
        "tools_used": [],
        "errors": [],
        "messages": [AIMessage(content=f"Plan created ({len(plan)} tasks): {reasoning}")],
        "context": {"planning_reasoning": reasoning},
    }


# ── Node: Executor ────────────────────────────────────────────────────────────

async def executor_node(state: AgentState) -> Dict[str, Any]:
    """
    Executes the current task using the most appropriate tool.
    Updates the plan with task results.
    """
    llm = get_llm(temperature=0.5)
    current_task = state.get("current_task", "")
    task_index = state.get("task_index", 0)
    tools_used = list(state.get("tools_used", []))
    results = list(state.get("results", []))
    errors = list(state.get("errors", []))
    plan = list(state.get("plan", []))

    available_tools = ToolRegistry.list_tools()
    tools_desc = "\n".join(
        f"- {t['name']}: {t['description'][:80]}" for t in available_tools
    )

    prev_context = "\n".join(f"Task {i+1} result: {r}" for i, r in enumerate(results))

    system_prompt = f"""You are an Executor Agent. Complete the given task using the available tools.

Available tools:
{tools_desc}

Previous results:
{prev_context or "None yet."}

To use a tool, respond with JSON:
{{"action": "use_tool", "tool": "<tool_name>", "params": {{"<param>": "<value>"}}, "reasoning": "..."}}

To answer directly without a tool:
{{"action": "direct_answer", "answer": "<your answer>", "reasoning": "..."}}"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Current task: {current_task}"),
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    task_result = ""
    tool_name = None

    try:
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        action_data = json.loads(content.strip())

        if action_data.get("action") == "use_tool":
            tool_name = action_data.get("tool", "")
            params = action_data.get("params", {})
            tool = ToolRegistry.get_tool(tool_name)

            if tool:
                output = await tool.execute(**params)
                if output.success:
                    task_result = str(output.result)[:2000]
                    tools_used.append(tool_name)
                else:
                    task_result = f"Tool error: {output.error}"
                    errors.append(task_result)
            else:
                task_result = f"Tool '{tool_name}' not found. Answering directly."
                tool_name = None

        elif action_data.get("action") == "direct_answer":
            task_result = action_data.get("answer", content)
        else:
            task_result = content

    except (json.JSONDecodeError, KeyError):
        task_result = content

    if task_index < len(plan):
        plan[task_index]["status"] = "completed"
        plan[task_index]["result"] = task_result

    results.append(f"[Task {task_index + 1}] {task_result}")

    log_msg = f"Task {task_index + 1} completed. Tool: {tool_name or 'none'}"
    logger.info(
        "executor_output",
        task_index=task_index,
        tool=tool_name,
        result_len=len(task_result),
    )

    return {
        "plan": plan,
        "results": results,
        "tools_used": tools_used,
        "errors": errors,
        "messages": [AIMessage(content=log_msg)],
    }


# ── Node: Task Router ─────────────────────────────────────────────────────────

def task_router_node(state: AgentState) -> Dict[str, Any]:
    """Advances to the next task or signals completion."""
    plan = state.get("plan", [])
    task_index = state.get("task_index", 0)
    next_index = task_index + 1

    if next_index < len(plan):
        return {
            "task_index": next_index,
            "current_task": plan[next_index]["task"],
        }
    else:
        return {"task_index": next_index, "current_task": None}


# ── Node: Reviewer (was: reflection) ─────────────────────────────────────────
# NOTE: named "reviewer_node" internally; graph node key is "reviewer"
# to avoid collision with the AgentState field "reflection".

def reviewer_node(state: AgentState) -> Dict[str, Any]:
    """
    Reviews all task results and decides if the goal is fully addressed.
    May request re-planning for incomplete or low-quality results.
    """
    llm = get_llm(temperature=0.2)
    goal = state["goal"]
    results = state.get("results", [])
    iteration_count = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)

    results_text = "\n".join(results) if results else "No results."

    system_prompt = """You are a Reviewer Agent. Assess whether the goal has been fully
and correctly addressed by the executor's results.

Respond with JSON only:
{"quality": "high|medium|low", "needs_replan": true|false, "critique": "...", "suggestions": "..."}

Set needs_replan to true ONLY if results are incomplete or wrong AND we have iterations left."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=f"Goal: {goal}\n\nResults:\n{results_text}\n\nIteration: {iteration_count}/{max_iterations}"
        ),
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    try:
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        data = json.loads(content.strip())
        needs_replan = data.get("needs_replan", False) and iteration_count < max_iterations
        critique = data.get("critique", "Results look good.")
    except (json.JSONDecodeError, KeyError):
        needs_replan = False
        critique = content[:500]

    logger.info("reviewer_output", needs_replan=needs_replan, critique=critique[:100])

    return {
        "reflection": critique,
        "needs_replan": needs_replan,
        "iteration_count": iteration_count + 1,
        "messages": [AIMessage(content=f"Review: {critique}")],
    }


# ── Node: Final Answer ────────────────────────────────────────────────────────

def final_answer_node(state: AgentState) -> Dict[str, Any]:
    """Synthesizes all results into a coherent final response."""
    llm = get_llm(temperature=0.4)
    goal = state["goal"]
    results = state.get("results", [])
    reflection = state.get("reflection", "")
    tools_used = state.get("tools_used", [])

    results_text = "\n".join(results) if results else "No results gathered."

    system_prompt = """You are a Response Synthesizer. Create a clear, well-structured final
answer that directly addresses the user's goal using all gathered information."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=(
                f"Goal: {goal}\n\n"
                f"Gathered information:\n{results_text}\n\n"
                f"Quality review: {reflection}\n\n"
                "Provide a comprehensive final answer:"
            )
        ),
    ]

    response = llm.invoke(messages)
    final_answer = response.content.strip()

    logger.info(
        "final_answer_generated",
        tools_used=tools_used,
        answer_len=len(final_answer),
    )

    return {
        "final_answer": final_answer,
        "messages": [AIMessage(content=final_answer)],
    }


# ── Routing conditions ─────────────────────────────────────────────────────────

def should_continue_tasks(state: AgentState) -> str:
    """Route: continue executing tasks or move to review."""
    plan = state.get("plan", [])
    task_index = state.get("task_index", 0)
    iteration_count = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)

    if iteration_count >= max_iterations:
        return "reflect"
    if task_index >= len(plan):
        return "reflect"
    return "execute"


def should_replan(state: AgentState) -> str:
    """Route: re-plan if reviewer requests it, else finalize."""
    if state.get("needs_replan", False):
        return "replan"
    return "finalize"


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_agent_graph():
    """
    Construct and compile the full multi-agent LangGraph.

    Returns:
        Compiled CompiledStateGraph ready for invocation.
    """
    graph = StateGraph(AgentState)

    # Register all nodes
    graph.add_node("node_planner", planner_node)
    graph.add_node("node_router", task_router_node)
    graph.add_node("node_executor", executor_node)
    graph.add_node("node_reviewer", reviewer_node)       # was "reflection" — renamed to avoid state key clash
    graph.add_node("node_final", final_answer_node)

    # Entry point
    graph.set_entry_point("node_planner")

    # Static edges
    graph.add_edge("node_planner", "node_executor")
    graph.add_edge("node_executor", "node_router")

    # Conditional: continue tasks or review?
    graph.add_conditional_edges(
        "node_router",
        should_continue_tasks,
        {"execute": "node_executor", "reflect": "node_reviewer"},
    )

    # Conditional: re-plan or finalize?
    graph.add_conditional_edges(
        "node_reviewer",
        should_replan,
        {"replan": "node_planner", "finalize": "node_final"},
    )

    # Terminal
    graph.add_edge("node_final", END)

    return graph.compile()


# Module-level singleton
_compiled_graph = None


def get_agent_graph():
    """Get or create the compiled agent graph (singleton)."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_agent_graph()
    return _compiled_graph


def reset_agent_graph() -> None:
    """Reset the graph singleton (used in tests)."""
    global _compiled_graph
    _compiled_graph = None
