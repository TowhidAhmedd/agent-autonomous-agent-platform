"""Unit tests for the tool system."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestToolRegistry:
    def test_all_tools_registered(self):
        from backend.tools.base import ToolRegistry
        import backend.tools.implementations  # ensure registered
        tools = ToolRegistry.list_tools()
        names = [t["name"] for t in tools]
        assert "calculator" in names
        assert "web_search" in names
        assert "web_fetch" in names
        assert "file_reader" in names
        assert "pdf_parser" in names
        assert "python_sandbox" in names
        assert "database_query" in names

    def test_get_tool_returns_instance(self):
        from backend.tools.base import ToolRegistry
        tool = ToolRegistry.get_tool("calculator")
        assert tool is not None
        assert tool.name == "calculator"

    def test_get_unknown_tool_returns_none(self):
        from backend.tools.base import ToolRegistry
        tool = ToolRegistry.get_tool("nonexistent_tool_xyz")
        assert tool is None

    def test_get_tools_skips_unknown(self):
        from backend.tools.base import ToolRegistry
        tools = ToolRegistry.get_tools(["calculator", "nonexistent"])
        assert len(tools) == 1
        assert tools[0].name == "calculator"


class TestCalculatorTool:
    @pytest.mark.asyncio
    async def test_basic_arithmetic(self):
        from backend.tools.implementations import CalculatorTool
        tool = CalculatorTool()

        result = await tool.execute(expression="2 + 2")
        assert result.success is True
        assert result.result == 4

        result = await tool.execute(expression="10 * 5")
        assert result.success is True
        assert result.result == 50

    @pytest.mark.asyncio
    async def test_math_functions(self):
        from backend.tools.implementations import CalculatorTool
        import math
        tool = CalculatorTool()

        result = await tool.execute(expression="sqrt(16)")
        assert result.success is True
        assert result.result == 4.0

        result = await tool.execute(expression="pi")
        assert result.success is True
        assert abs(result.result - math.pi) < 0.001

    @pytest.mark.asyncio
    async def test_division_by_zero(self):
        from backend.tools.implementations import CalculatorTool
        tool = CalculatorTool()
        result = await tool.execute(expression="1/0")
        assert result.success is False
        assert "zero" in result.error.lower()

    @pytest.mark.asyncio
    async def test_power_operator(self):
        from backend.tools.implementations import CalculatorTool
        tool = CalculatorTool()
        result = await tool.execute(expression="2^8")
        assert result.success is True
        assert result.result == 256


class TestPythonSandboxTool:
    @pytest.mark.asyncio
    async def test_basic_execution(self):
        from backend.tools.implementations import PythonSandboxTool
        tool = PythonSandboxTool()
        result = await tool.execute(code="print(1 + 1)")
        assert result.success is True
        assert "2" in result.result

    @pytest.mark.asyncio
    async def test_blocks_os_import(self):
        from backend.tools.implementations import PythonSandboxTool
        tool = PythonSandboxTool()
        result = await tool.execute(code="import os\nprint(os.getcwd())")
        assert result.success is False
        assert "os" in result.error

    @pytest.mark.asyncio
    async def test_blocks_sys_import(self):
        from backend.tools.implementations import PythonSandboxTool
        tool = PythonSandboxTool()
        result = await tool.execute(code="import sys")
        assert result.success is False

    @pytest.mark.asyncio
    async def test_syntax_error(self):
        from backend.tools.implementations import PythonSandboxTool
        tool = PythonSandboxTool()
        result = await tool.execute(code="def broken(:\n  pass")
        assert result.success is False
        assert "syntax" in result.error.lower()

    @pytest.mark.asyncio
    async def test_no_output(self):
        from backend.tools.implementations import PythonSandboxTool
        tool = PythonSandboxTool()
        result = await tool.execute(code="x = 42")
        assert result.success is True
        assert "No output" in result.result

    @pytest.mark.asyncio
    async def test_math_usage(self):
        from backend.tools.implementations import PythonSandboxTool
        tool = PythonSandboxTool()
        result = await tool.execute(code="import math\nprint(math.sqrt(144))")
        assert result.success is True
        assert "12.0" in result.result


class TestDatabaseQueryTool:
    @pytest.mark.asyncio
    async def test_blocks_non_select(self):
        from backend.tools.implementations import DatabaseQueryTool
        tool = DatabaseQueryTool()
        for stmt in ["DROP TABLE users", "DELETE FROM users", "UPDATE users SET x=1"]:
            result = await tool.execute(query=stmt)
            assert result.success is False

    @pytest.mark.asyncio
    async def test_blocks_dangerous_keywords(self):
        from backend.tools.implementations import DatabaseQueryTool
        tool = DatabaseQueryTool()
        result = await tool.execute(query="SELECT * FROM users; DROP TABLE users")
        assert result.success is False
