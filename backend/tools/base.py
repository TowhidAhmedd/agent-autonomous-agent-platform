"""
Base tool interface and tool registry for the agent platform.
All tools must inherit from BaseTool and be registered here.
"""
import abc
from typing import Any, ClassVar, Dict, List, Optional, Type

from pydantic import BaseModel, Field

from backend.core.logging import get_logger

logger = get_logger(__name__)


class ToolInput(BaseModel):
    """Base model for tool inputs."""
    pass


class ToolOutput(BaseModel):
    """Standardized tool output."""
    success: bool
    result: Any
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BaseTool(abc.ABC):
    """
    Abstract base class for all agent tools.

    Every tool must implement:
    - name: Unique tool identifier
    - description: Human-readable description for LLM tool selection
    - execute(): Core execution logic
    """

    name: ClassVar[str]
    description: ClassVar[str]

    @abc.abstractmethod
    async def execute(self, **kwargs) -> ToolOutput:
        """
        Execute the tool with given parameters.

        Returns:
            ToolOutput with success status and results
        """
        pass

    def to_langchain_tool(self):
        """Convert to LangChain tool format."""
        from langchain.tools import StructuredTool

        async def _run(**kwargs):
            output = await self.execute(**kwargs)
            if not output.success:
                return f"Error: {output.error}"
            return str(output.result)

        return StructuredTool.from_function(
            coroutine=_run,
            name=self.name,
            description=self.description,
        )

    def __repr__(self) -> str:
        return f"<Tool(name={self.name})>"


class ToolRegistry:
    """
    Central registry for all available tools.
    Allows dynamic tool discovery and instantiation.
    """

    _tools: Dict[str, Type[BaseTool]] = {}
    _instances: Dict[str, BaseTool] = {}

    @classmethod
    def register(cls, tool_class: Type[BaseTool]) -> Type[BaseTool]:
        """Register a tool class (decorator)."""
        cls._tools[tool_class.name] = tool_class
        logger.debug("tool_registered", tool_name=tool_class.name)
        return tool_class

    @classmethod
    def get_tool(cls, name: str) -> Optional[BaseTool]:
        """Get an instantiated tool by name."""
        if name not in cls._instances:
            if name not in cls._tools:
                logger.warning("tool_not_found", tool_name=name)
                return None
            cls._instances[name] = cls._tools[name]()
        return cls._instances[name]

    @classmethod
    def get_tools(cls, names: List[str]) -> List[BaseTool]:
        """Get multiple tools by name, skipping unavailable ones."""
        tools = []
        for name in names:
            tool = cls.get_tool(name)
            if tool:
                tools.append(tool)
        return tools

    @classmethod
    def list_tools(cls) -> List[Dict[str, str]]:
        """List all registered tools with their descriptions."""
        return [
            {"name": name, "description": tool_class.description}
            for name, tool_class in cls._tools.items()
        ]

    @classmethod
    def get_all_tools(cls) -> List[BaseTool]:
        """Get instances of all registered tools."""
        return [cls.get_tool(name) for name in cls._tools]
