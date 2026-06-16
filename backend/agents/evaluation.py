"""
Agent Evaluation System.
Measures accuracy, tool selection quality, and response quality.
"""
from typing import Any, Dict, List, Optional

from backend.core.logging import get_logger

logger = get_logger(__name__)


class AgentEvaluator:
    """
    Evaluates agent performance across multiple dimensions.

    Dimensions:
    - Accuracy: Does the answer correctly address the goal?
    - Tool Selection: Were appropriate tools chosen?
    - Response Quality: Is the response clear, complete, and well-structured?
    """

    def __init__(self):
        pass

    async def evaluate(
        self,
        goal: str,
        response: str,
        tools_used: List[str],
        expected_answer: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate an agent response and return structured scores.

        Args:
            goal: The original user goal
            response: The agent's final answer
            tools_used: List of tool names that were invoked
            expected_answer: Optional ground truth for accuracy measurement
            task_id: Optional task ID for DB storage

        Returns:
            Dict with individual scores and overall evaluation
        """
        from backend.core.llm import get_llm

        llm = get_llm(temperature=0.1)

        accuracy_score = await self._score_accuracy(llm, goal, response, expected_answer)
        tool_score = self._score_tool_selection(goal, tools_used)
        quality_score = await self._score_response_quality(llm, goal, response)

        overall = round((accuracy_score + tool_score + quality_score) / 3, 2)

        evaluation = {
            "task_id": task_id,
            "goal": goal,
            "scores": {
                "accuracy": accuracy_score,
                "tool_selection": tool_score,
                "response_quality": quality_score,
                "overall": overall,
            },
            "tools_used": tools_used,
            "grade": self._grade(overall),
            "pass": overall >= 6.0,
        }

        logger.info("evaluation_complete", task_id=task_id, overall=overall)
        return evaluation

    async def _score_accuracy(
        self,
        llm,
        goal: str,
        response: str,
        expected: Optional[str] = None,
    ) -> float:
        """Score 0-10: how well the response addresses the goal."""
        import json

        if expected:
            prompt = (
                f"Goal: {goal}\nExpected: {expected}\nActual: {response}\n"
                "Score how accurately the actual response matches the expected (0-10). "
                "Return JSON: {\"score\": 8.5, \"reason\": \"...\"}"
            )
        else:
            prompt = (
                f"Goal: {goal}\nResponse: {response}\n"
                "Score how well this response addresses the goal (0-10). "
                "Return JSON: {\"score\": 8.5, \"reason\": \"...\"}"
            )

        from langchain_core.messages import HumanMessage
        resp = llm.invoke([HumanMessage(content=prompt)])
        content = resp.content.strip()
        try:
            if "```" in content:
                content = content.split("```")[1].lstrip("json").strip()
            data = json.loads(content)
            return float(data.get("score", 7.0))
        except Exception:
            return 7.0

    def _score_tool_selection(self, goal: str, tools_used: List[str]) -> float:
        """Heuristic scoring of tool selection appropriateness."""
        if not tools_used:
            # No tools — acceptable for simple Q&A
            return 7.5

        score = 8.0
        goal_lower = goal.lower()

        # Reward relevant tool usage
        if any(kw in goal_lower for kw in ["search", "find", "look up", "latest"]):
            if "web_search" in tools_used:
                score += 1.0
        if any(kw in goal_lower for kw in ["calculate", "compute", "math", "sum"]):
            if "calculator" in tools_used:
                score += 1.0
        if any(kw in goal_lower for kw in ["code", "program", "script", "function"]):
            if "python_sandbox" in tools_used:
                score += 0.5

        # Penalize excess tools
        if len(tools_used) > 5:
            score -= 0.5

        return min(10.0, max(0.0, score))

    async def _score_response_quality(self, llm, goal: str, response: str) -> float:
        """Score 0-10: clarity, structure, and completeness of response."""
        import json
        from langchain_core.messages import HumanMessage

        prompt = (
            f"Evaluate this AI response for quality:\n\nGoal: {goal}\nResponse: {response}\n\n"
            "Rate on: clarity (is it readable?), completeness (does it fully answer?), "
            "structure (is it well-organized?).\n"
            "Return JSON: {\"score\": 8.0, \"strengths\": [\"...\"], \"weaknesses\": [\"...\"]}"
        )

        resp = llm.invoke([HumanMessage(content=prompt)])
        content = resp.content.strip()
        try:
            if "```" in content:
                content = content.split("```")[1].lstrip("json").strip()
            data = json.loads(content)
            return float(data.get("score", 7.0))
        except Exception:
            return 7.0

    def _grade(self, score: float) -> str:
        if score >= 9.0:
            return "A"
        elif score >= 8.0:
            return "B"
        elif score >= 7.0:
            return "C"
        elif score >= 6.0:
            return "D"
        else:
            return "F"


# Workflow templates
WORKFLOW_TEMPLATES = {
    "research_workflow": {
        "name": "Research Workflow",
        "description": "Deep research on any topic using web search and synthesis",
        "steps": [
            {"step": 1, "task": "Search for primary sources and key information"},
            {"step": 2, "task": "Gather additional context and related facts"},
            {"step": 3, "task": "Synthesize findings into a comprehensive report"},
            {"step": 4, "task": "Review and verify accuracy of the report"},
        ],
        "default_tools": ["web_search", "web_fetch"],
        "template_type": "research",
    },
    "coding_workflow": {
        "name": "Coding Workflow",
        "description": "Generate, test, and explain code for any programming task",
        "steps": [
            {"step": 1, "task": "Understand requirements and design solution architecture"},
            {"step": 2, "task": "Write the core implementation code"},
            {"step": 3, "task": "Test the code for correctness"},
            {"step": 4, "task": "Add documentation and usage examples"},
        ],
        "default_tools": ["python_sandbox", "web_search"],
        "template_type": "coding",
    },
    "data_analysis_workflow": {
        "name": "Data Analysis Workflow",
        "description": "Analyze data, compute statistics, and produce insights",
        "steps": [
            {"step": 1, "task": "Load and inspect the data structure"},
            {"step": 2, "task": "Clean and preprocess the data"},
            {"step": 3, "task": "Compute key statistics and metrics"},
            {"step": 4, "task": "Identify patterns and generate insights"},
            {"step": 5, "task": "Summarize findings and recommendations"},
        ],
        "default_tools": ["python_sandbox", "calculator", "database_query"],
        "template_type": "data_analysis",
    },
}
