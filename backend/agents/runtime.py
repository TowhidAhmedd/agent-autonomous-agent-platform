"""
Agent runtime — orchestrates full agent execution.
Manages task lifecycle, DB persistence, token tracking, and feedback.
"""
import time
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Dict, List, Optional

from langchain_core.messages import HumanMessage

from backend.core.config import settings
from backend.core.exceptions import AgentExecutionError
from backend.core.logging import get_logger
from backend.database.models import TaskStatus
from backend.database.repositories import TaskRepository
from backend.langgraph.state import AgentState
from backend.langgraph.workflow import get_agent_graph
from backend.memory.memory import AgentMemory

logger = get_logger(__name__)

# Cost per 1K tokens (approximate, update as needed)
COST_PER_1K_TOKENS = {
    "gpt-4-turbo-preview": 0.01,
    "gpt-4o": 0.005,
    "gpt-3.5-turbo": 0.0005,
    "mixtral-8x7b-32768": 0.00027,
}


def estimate_cost(model: str, total_tokens: int) -> float:
    """Estimate API cost based on model and token count."""
    rate = COST_PER_1K_TOKENS.get(model, 0.001)
    return round((total_tokens / 1000) * rate, 6)


class AgentRuntime:
    """
    High-level runtime that wraps the LangGraph agent with:
    - Database task tracking
    - Token usage monitoring
    - Memory integration
    - Step-by-step progress logging
    - Feedback storage
    """

    def __init__(self, task_repo: TaskRepository):
        self.task_repo = task_repo
        self.graph = get_agent_graph()

    async def run(
        self,
        task_id: str,
        goal: str,
        user_id: str,
        agent_config: Optional[Dict] = None,
        use_rag: bool = False,
        rag_namespace: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute an agent task end-to-end.

        Args:
            task_id: DB task ID to update throughout execution
            goal: The user's goal/question
            user_id: Owning user ID
            agent_config: Optional agent configuration overrides
            use_rag: Whether to prepend RAG context to the goal
            rag_namespace: Pinecone namespace for RAG retrieval

        Returns:
            Dict with final_answer, steps, tools_used, token_usage, etc.
        """
        start_time = time.time()
        memory = AgentMemory(user_id=user_id, session_id=task_id)
        agent_cfg = agent_config or {}

        # Mark task as running
        await self.task_repo.update_status(task_id, TaskStatus.RUNNING)
        logger.info("agent_run_started", task_id=task_id, goal=goal[:100])

        try:
            # Optionally augment goal with RAG context
            augmented_goal = goal
            if use_rag and rag_namespace:
                from backend.rag.pipeline import rag_pipeline
                chunks = await rag_pipeline.retrieve(
                    query=goal,
                    namespace=rag_namespace,
                    top_k=3,
                )
                if chunks:
                    rag_context = "\n".join(c["text"] for c in chunks)
                    augmented_goal = (
                        f"{goal}\n\n[Relevant knowledge base context:]\n{rag_context}"
                    )

            # Optionally retrieve long-term memories
            memories = await memory.recall(goal, top_k=3)
            if memories:
                memory_context = memory.format_memories_as_context(memories)
                augmented_goal = f"{augmented_goal}\n\n{memory_context}"

            # Build initial state
            initial_state: AgentState = {
                "messages": [HumanMessage(content=augmented_goal)],
                "goal": augmented_goal,
                "plan": [],
                "current_task": None,
                "task_index": 0,
                "results": [],
                "tools_used": [],
                "reflection": None,
                "needs_replan": False,
                "final_answer": None,
                "iteration_count": 0,
                "max_iterations": agent_cfg.get("max_iterations", 3),
                "errors": [],
                "context": {"user_id": user_id, "task_id": task_id},
            }

            # Execute the graph
            final_state = await self.graph.ainvoke(initial_state)

            # Extract results
            final_answer = final_state.get("final_answer", "No answer generated.")
            tools_used = list(set(final_state.get("tools_used", [])))
            plan = final_state.get("plan", [])
            errors = final_state.get("errors", [])

            # Build step log for DB storage
            steps = []
            for i, message in enumerate(final_state.get("messages", [])):
                steps.append({
                    "step": i + 1,
                    "type": message.__class__.__name__,
                    "content": str(message.content)[:500],
                })

            # Estimate token usage (approximate from response lengths)
            total_chars = sum(len(str(m.content)) for m in final_state.get("messages", []))
            estimated_tokens = max(1, total_chars // 4)
            prompt_tokens = estimated_tokens // 2
            completion_tokens = estimated_tokens - prompt_tokens
            model_name = agent_cfg.get("model", settings.DEFAULT_MODEL)
            cost = estimate_cost(model_name, estimated_tokens)

            # Update DB
            elapsed_ms = int((time.time() - start_time) * 1000)
            await self.task_repo.update_status(
                task_id, TaskStatus.COMPLETED, result=final_answer
            )
            await self.task_repo.update_token_usage(
                task_id, prompt_tokens, completion_tokens, cost
            )
            await self.task_repo.update(
                task_id,
                steps=steps,
                tools_used=tools_used,
                execution_time_ms=elapsed_ms,
            )

            # Store important information in long-term memory
            if final_answer and len(final_answer) > 50:
                await memory.remember(
                    f"Task goal: {goal[:200]}\nAnswer summary: {final_answer[:300]}",
                    metadata={"task_id": task_id, "user_id": user_id},
                )

            logger.info(
                "agent_run_completed",
                task_id=task_id,
                elapsed_ms=elapsed_ms,
                tokens=estimated_tokens,
            )

            return {
                "task_id": task_id,
                "final_answer": final_answer,
                "plan": plan,
                "steps": steps,
                "tools_used": tools_used,
                "errors": errors,
                "token_usage": {
                    "prompt": prompt_tokens,
                    "completion": completion_tokens,
                    "total": estimated_tokens,
                },
                "estimated_cost": cost,
                "execution_time_ms": elapsed_ms,
                "status": "completed",
            }

        except Exception as e:
            error_msg = str(e)
            elapsed_ms = int((time.time() - start_time) * 1000)
            logger.error("agent_run_failed", task_id=task_id, error=error_msg)

            await self.task_repo.update_status(
                task_id, TaskStatus.FAILED, error=error_msg
            )
            await self.task_repo.update(task_id, execution_time_ms=elapsed_ms)

            raise AgentExecutionError(
                f"Agent execution failed for task {task_id}: {error_msg}"
            ) from e
