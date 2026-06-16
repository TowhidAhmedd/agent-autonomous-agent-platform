"""
Specialized agent implementations for the platform.
Each agent has a distinct role and system prompt, built on the base LangGraph workflow.
"""
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from backend.core.logging import get_logger
from backend.tools.base import ToolRegistry

logger = get_logger(__name__)


class BaseAgent:
    """Base class for all specialized agents."""

    ROLE = "general"
    DEFAULT_TOOLS: List[str] = []
    SYSTEM_PROMPT = "You are a helpful AI agent."

    def __init__(
        self,
        name: str = "Agent",
        model: Optional[str] = None,
        temperature: float = 0.7,
        tools: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
    ):
        self.name = name
        self.model = model
        self.temperature = temperature
        self.tool_names = tools or self.DEFAULT_TOOLS
        self.system_prompt = system_prompt or self.SYSTEM_PROMPT

    @property
    def tools(self):
        return ToolRegistry.get_tools(self.tool_names)

    def get_llm(self):
        from backend.core.llm import get_llm
        return get_llm(temperature=self.temperature, model=self.model)

    async def run(self, goal: str, context: Optional[Dict] = None) -> str:
        """
        Run this agent on a goal and return the text response.
        Uses a simple prompt-response loop (not full LangGraph).
        """
        llm = self.get_llm()
        context_str = str(context) if context else ""
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"Goal: {goal}\n\nContext: {context_str}" if context_str else f"Goal: {goal}"),
        ]
        response = llm.invoke(messages)
        return response.content.strip()

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name}, role={self.ROLE})>"


class PlannerAgent(BaseAgent):
    """
    Decomposes complex goals into structured execution plans.
    Returns a numbered task list with tool recommendations.
    """

    ROLE = "planner"
    DEFAULT_TOOLS = []
    SYSTEM_PROMPT = """You are an expert Planner Agent specializing in task decomposition.

Your job:
1. Analyze the user's goal carefully
2. Break it down into 2-5 concrete, executable subtasks
3. Order tasks logically (dependencies first)
4. Suggest appropriate tools for each task
5. Identify potential blockers or unknowns

Output a clear, actionable plan. Be specific and practical."""

    async def create_plan(self, goal: str) -> Dict[str, Any]:
        """Create a structured plan for the given goal."""
        import json
        llm = self.get_llm()
        available_tools = [t["name"] for t in ToolRegistry.list_tools()]

        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(
                content=(
                    f"Goal: {goal}\n\n"
                    f"Available tools: {', '.join(available_tools)}\n\n"
                    "Return JSON: {{\"tasks\": [{{\"id\": 1, \"task\": \"...\", \"tool\": \"...\"}}], \"reasoning\": \"...\"}}"
                )
            ),
        ]

        response = llm.invoke(messages)
        content = response.content.strip()

        try:
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            return json.loads(content.strip())
        except Exception:
            return {"tasks": [{"id": 1, "task": goal, "tool": None}], "reasoning": "Direct execution"}


class ResearchAgent(BaseAgent):
    """
    Conducts web research and synthesizes information from multiple sources.
    """

    ROLE = "researcher"
    DEFAULT_TOOLS = ["web_search", "web_fetch"]
    SYSTEM_PROMPT = """You are a Research Agent with access to web search.

Your job:
1. Search for relevant, accurate information on the topic
2. Evaluate source credibility
3. Synthesize findings from multiple sources
4. Present information clearly with key facts highlighted
5. Note any conflicting information or uncertainties

Always cite sources when possible. Be factual and objective."""

    async def research(self, topic: str, depth: int = 3) -> str:
        """Research a topic and return synthesized findings."""
        search_tool = ToolRegistry.get_tool("web_search")
        if not search_tool:
            return await self.run(topic)

        results = await search_tool.execute(query=topic, max_results=depth)
        if not results.success:
            return await self.run(f"Explain what you know about: {topic}")

        search_context = "\n\n".join(
            f"Source: {r.get('url', 'unknown')}\n{r.get('snippet', '')}"
            for r in (results.result or [])
        )

        llm = self.get_llm()
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(
                content=(
                    f"Research topic: {topic}\n\n"
                    f"Search results:\n{search_context}\n\n"
                    "Synthesize these findings into a comprehensive answer."
                )
            ),
        ]
        response = llm.invoke(messages)
        return response.content.strip()


class CodingAgent(BaseAgent):
    """
    Generates, explains, and debugs code.
    """

    ROLE = "coder"
    DEFAULT_TOOLS = ["python_sandbox", "web_search"]
    SYSTEM_PROMPT = """You are an expert Coding Agent with deep programming knowledge.

Your capabilities:
1. Write clean, well-documented, production-quality code
2. Explain code logic clearly
3. Debug and fix errors
4. Suggest best practices and optimizations
5. Support multiple languages (Python, JavaScript, SQL, etc.)

Always include:
- Clear comments
- Error handling
- Example usage
- Time/space complexity for algorithms"""

    async def generate_code(self, requirement: str, language: str = "python") -> str:
        """Generate code for a given requirement."""
        return await self.run(
            f"Write {language} code for: {requirement}",
            context={"language": language},
        )

    async def explain_code(self, code: str) -> str:
        """Explain what a piece of code does."""
        llm = self.get_llm()
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"Explain this code in detail:\n\n```\n{code}\n```"),
        ]
        response = llm.invoke(messages)
        return response.content.strip()

    async def debug_code(self, code: str, error: str) -> str:
        """Debug code given an error message."""
        llm = self.get_llm()
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(
                content=(
                    f"Debug this code:\n\n```\n{code}\n```\n\n"
                    f"Error message:\n{error}\n\n"
                    "Provide the fixed code with explanation."
                )
            ),
        ]
        response = llm.invoke(messages)
        return response.content.strip()


class ReviewerAgent(BaseAgent):
    """
    Critiques and improves the quality of agent outputs.
    """

    ROLE = "reviewer"
    DEFAULT_TOOLS = []
    SYSTEM_PROMPT = """You are a critical Reviewer Agent.

Your job:
1. Evaluate the quality, accuracy, and completeness of outputs
2. Identify errors, gaps, and areas for improvement
3. Check if the original goal was fully addressed
4. Suggest specific improvements
5. Rate overall quality (1-10)

Be constructive but thorough. Don't miss important issues."""

    async def review(self, goal: str, output: str) -> Dict[str, Any]:
        """Review an output against its original goal."""
        import json
        llm = self.get_llm()
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(
                content=(
                    f"Original goal: {goal}\n\n"
                    f"Output to review:\n{output}\n\n"
                    "Return JSON: {\"score\": 8, \"issues\": [\"...\"], "
                    "\"improvements\": [\"...\"], \"verdict\": \"approved|needs_revision\"}"
                )
            ),
        ]
        response = llm.invoke(messages)
        content = response.content.strip()

        try:
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            return json.loads(content.strip())
        except Exception:
            return {
                "score": 7,
                "issues": [],
                "improvements": [content],
                "verdict": "approved",
            }


class MemoryAgent(BaseAgent):
    """
    Manages agent memory — storing and retrieving relevant information.
    """

    ROLE = "memory"
    DEFAULT_TOOLS = []
    SYSTEM_PROMPT = """You are a Memory Agent responsible for knowledge management.

Your job:
1. Identify important information worth remembering from conversations
2. Extract key facts, preferences, and learnings
3. Formulate concise memory entries (1-2 sentences each)
4. Filter out noise and redundant information
5. Organize memories by category (user_preference, fact, task_result, etc.)

Focus on information that will be useful for future interactions."""

    async def extract_memories(self, text: str) -> List[Dict[str, Any]]:
        """Extract memorable facts from text."""
        import json
        llm = self.get_llm()
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(
                content=(
                    f"Extract important memories from this text:\n\n{text}\n\n"
                    "Return JSON: {\"memories\": [{\"content\": \"...\", \"category\": \"...\", "
                    "\"importance\": 0.8}]}"
                )
            ),
        ]
        response = llm.invoke(messages)
        content = response.content.strip()

        try:
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            data = json.loads(content.strip())
            return data.get("memories", [])
        except Exception:
            return []


# ── Agent Factory ──────────────────────────────────────────────────────────────

AGENT_CLASS_MAP = {
    "planner": PlannerAgent,
    "researcher": ResearchAgent,
    "coder": CodingAgent,
    "reviewer": ReviewerAgent,
    "memory": MemoryAgent,
    "general": BaseAgent,
}


def create_agent(
    role: str,
    name: str = "Agent",
    model: Optional[str] = None,
    temperature: float = 0.7,
    tools: Optional[List[str]] = None,
    system_prompt: Optional[str] = None,
) -> BaseAgent:
    """
    Factory function to create a typed agent by role.

    Args:
        role: One of 'planner', 'researcher', 'coder', 'reviewer', 'memory', 'general'
        name: Display name for the agent
        model: LLM model override
        temperature: Sampling temperature
        tools: Tool names to equip
        system_prompt: Custom system prompt override

    Returns:
        Configured agent instance
    """
    agent_class = AGENT_CLASS_MAP.get(role, BaseAgent)
    return agent_class(
        name=name,
        model=model,
        temperature=temperature,
        tools=tools,
        system_prompt=system_prompt,
    )
