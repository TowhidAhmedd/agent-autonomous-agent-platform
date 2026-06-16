"""
Concrete tool implementations for the agent platform.
Each tool is registered in the global ToolRegistry.
"""
import ast
import io
import math
import os
import re
import sys
import textwrap
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional

import httpx
import requests
from bs4 import BeautifulSoup

from backend.core.logging import get_logger
from backend.tools.base import BaseTool, ToolOutput, ToolRegistry

logger = get_logger(__name__)


@ToolRegistry.register
class CalculatorTool(BaseTool):
    """Mathematical calculator tool."""

    name = "calculator"
    description = (
        "Performs mathematical calculations. "
        "Input: a mathematical expression as a string. "
        "Supports arithmetic, trigonometry, logarithms. "
        "Example: '2 + 2', 'sqrt(16)', 'sin(3.14/2)'"
    )

    # Safe math functions available to the calculator
    _SAFE_FUNCTIONS = {
        "abs": abs, "round": round, "min": min, "max": max,
        "sum": sum, "pow": pow, "sqrt": math.sqrt, "ceil": math.ceil,
        "floor": math.floor, "log": math.log, "log10": math.log10,
        "log2": math.log2, "exp": math.exp, "sin": math.sin,
        "cos": math.cos, "tan": math.tan, "asin": math.asin,
        "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
        "pi": math.pi, "e": math.e, "inf": math.inf,
    }

    async def execute(self, expression: str, **kwargs) -> ToolOutput:
        """
        Safely evaluate a mathematical expression.

        Args:
            expression: Math expression string to evaluate

        Returns:
            ToolOutput with numeric result
        """
        try:
            # Sanitize: only allow safe characters
            clean = re.sub(r"[^0-9\.\+\-\*\/\(\)\^\s\,a-zA-Z\_]", "", expression)
            clean = clean.replace("^", "**")

            result = eval(clean, {"__builtins__": {}}, self._SAFE_FUNCTIONS)  # noqa: S307
            return ToolOutput(
                success=True,
                result=result,
                metadata={"expression": expression, "cleaned": clean},
            )
        except ZeroDivisionError:
            return ToolOutput(success=False, result=None, error="Division by zero")
        except Exception as e:
            return ToolOutput(success=False, result=None, error=f"Calculation error: {e}")


@ToolRegistry.register
class WebSearchTool(BaseTool):
    """DuckDuckGo web search tool."""

    name = "web_search"
    description = (
        "Search the web for current information. "
        "Input: a search query string. "
        "Returns: list of search results with titles, URLs, and snippets. "
        "Use for: current events, factual lookups, research."
    )

    async def execute(self, query: str, max_results: int = 5, **kwargs) -> ToolOutput:
        """
        Search DuckDuckGo for the given query.

        Args:
            query: Search query string
            max_results: Maximum number of results to return

        Returns:
            ToolOutput with list of search results
        """
        try:
            from duckduckgo_search import DDGS

            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                    })

            if not results:
                return ToolOutput(
                    success=True,
                    result=[],
                    metadata={"query": query, "message": "No results found"},
                )

            return ToolOutput(
                success=True,
                result=results,
                metadata={"query": query, "result_count": len(results)},
            )
        except Exception as e:
            logger.error("web_search_error", query=query, error=str(e))
            return ToolOutput(success=False, result=None, error=f"Search failed: {e}")


@ToolRegistry.register
class WebFetchTool(BaseTool):
    """Fetches and parses content from a URL."""

    name = "web_fetch"
    description = (
        "Fetches and extracts text content from a webpage URL. "
        "Input: a valid HTTP/HTTPS URL. "
        "Returns: cleaned text content from the page. "
        "Use for: reading articles, documentation, web pages."
    )

    async def execute(self, url: str, max_chars: int = 5000, **kwargs) -> ToolOutput:
        """
        Fetch and parse a webpage.

        Args:
            url: URL to fetch
            max_chars: Maximum characters to return

        Returns:
            ToolOutput with page text content
        """
        try:
            async with httpx.AsyncClient(
                timeout=15.0,
                headers={"User-Agent": "Mozilla/5.0 AgentPlatform/1.0"},
                follow_redirects=True,
            ) as client:
                response = await client.get(url)
                response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            # Remove noise elements
            for element in soup(["script", "style", "nav", "footer", "header", "aside"]):
                element.decompose()

            text = soup.get_text(separator="\n", strip=True)
            # Clean multiple blank lines
            text = re.sub(r"\n{3,}", "\n\n", text)
            text = text[:max_chars]

            return ToolOutput(
                success=True,
                result=text,
                metadata={"url": url, "char_count": len(text)},
            )
        except httpx.TimeoutException:
            return ToolOutput(success=False, result=None, error=f"Timeout fetching {url}")
        except Exception as e:
            return ToolOutput(success=False, result=None, error=f"Fetch failed: {e}")


@ToolRegistry.register
class FileReaderTool(BaseTool):
    """Reads content from local files."""

    name = "file_reader"
    description = (
        "Reads and returns content from a local text file. "
        "Input: file path relative to the working directory. "
        "Supports: .txt, .md, .py, .json, .csv, .html, .xml files. "
        "Returns: file content as text."
    )

    _ALLOWED_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv", ".html", ".xml", ".yaml", ".yml"}
    _MAX_SIZE_BYTES = 1024 * 1024  # 1MB

    async def execute(self, file_path: str, **kwargs) -> ToolOutput:
        """
        Read a local file.

        Args:
            file_path: Path to the file

        Returns:
            ToolOutput with file content
        """
        try:
            from pathlib import Path

            path = Path(file_path).resolve()

            # Security: prevent path traversal
            if not str(path).startswith(str(Path.cwd())):
                # Allow uploads directory
                uploads_path = Path("./uploads").resolve()
                if not str(path).startswith(str(uploads_path)):
                    return ToolOutput(
                        success=False,
                        result=None,
                        error="Access denied: path outside allowed directories",
                    )

            if not path.exists():
                return ToolOutput(success=False, result=None, error=f"File not found: {file_path}")

            if path.suffix.lower() not in self._ALLOWED_EXTENSIONS:
                return ToolOutput(
                    success=False,
                    result=None,
                    error=f"Unsupported file type: {path.suffix}",
                )

            if path.stat().st_size > self._MAX_SIZE_BYTES:
                return ToolOutput(
                    success=False,
                    result=None,
                    error=f"File too large (max {self._MAX_SIZE_BYTES // 1024}KB)",
                )

            content = path.read_text(encoding="utf-8", errors="replace")
            return ToolOutput(
                success=True,
                result=content,
                metadata={"file_path": str(path), "size_bytes": path.stat().st_size},
            )
        except Exception as e:
            return ToolOutput(success=False, result=None, error=f"File read error: {e}")


@ToolRegistry.register
class PDFParserTool(BaseTool):
    """Parses text content from PDF files."""

    name = "pdf_parser"
    description = (
        "Extracts and returns text content from a PDF file. "
        "Input: path to a PDF file. "
        "Returns: extracted text from all pages. "
        "Use for: reading PDF documents, research papers, reports."
    )

    async def execute(self, file_path: str, max_pages: int = 20, **kwargs) -> ToolOutput:
        """
        Extract text from a PDF file.

        Args:
            file_path: Path to the PDF file
            max_pages: Maximum number of pages to extract

        Returns:
            ToolOutput with extracted text
        """
        try:
            import pypdf

            with open(file_path, "rb") as f:
                reader = pypdf.PdfReader(f)
                total_pages = len(reader.pages)
                pages_to_read = min(total_pages, max_pages)

                text_parts = []
                for i in range(pages_to_read):
                    page_text = reader.pages[i].extract_text()
                    if page_text:
                        text_parts.append(f"--- Page {i + 1} ---\n{page_text}")

            full_text = "\n\n".join(text_parts)
            return ToolOutput(
                success=True,
                result=full_text,
                metadata={
                    "file_path": file_path,
                    "total_pages": total_pages,
                    "pages_extracted": pages_to_read,
                },
            )
        except FileNotFoundError:
            return ToolOutput(success=False, result=None, error=f"PDF not found: {file_path}")
        except Exception as e:
            return ToolOutput(success=False, result=None, error=f"PDF parse error: {e}")


@ToolRegistry.register
class PythonSandboxTool(BaseTool):
    """Executes Python code in a restricted sandbox."""

    name = "python_sandbox"
    description = (
        "Executes Python code safely in a sandboxed environment. "
        "Input: valid Python code as a string. "
        "Returns: stdout output from the code execution. "
        "Use for: data analysis, calculations, string manipulation, list processing. "
        "NOTE: No file I/O, network, or system access available."
    )

    # Blocked module names (checked as whole import targets)
    _BLOCKED_MODULES = {
        "os", "sys", "subprocess", "socket", "requests", "httpx",
        "urllib", "ftplib", "smtplib", "importlib", "builtins",
        "shutil", "pathlib", "glob", "tempfile", "signal", "ctypes",
    }

    async def execute(self, code: str, timeout: int = 10, **kwargs) -> ToolOutput:
        """
        Execute Python code in a restricted environment.

        Args:
            code: Python code to execute
            timeout: Maximum execution time in seconds

        Returns:
            ToolOutput with stdout output
        """
        try:
            # Security: scan AST for blocked imports (not string matching)
            try:
                tree = ast.parse(code)
            except SyntaxError as e:
                return ToolOutput(success=False, result=None, error=f"Syntax error: {e}")

            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    # ast.Import: names is list of alias; ast.ImportFrom: module is str
                    if isinstance(node, ast.Import):
                        imported = [alias.name.split(".")[0] for alias in node.names]
                    else:
                        imported = [node.module.split(".")[0]] if node.module else []
                    for mod in imported:
                        if mod in self._BLOCKED_MODULES:
                            return ToolOutput(
                                success=False,
                                result=None,
                                error=f"Security violation: import of '{mod}' is not allowed",
                            )

            # Capture stdout
            stdout_capture = io.StringIO()
            safe_globals = {
                "__builtins__": {
                    "print": print,
                    "range": range,
                    "len": len,
                    "str": str,
                    "int": int,
                    "float": float,
                    "list": list,
                    "dict": dict,
                    "tuple": tuple,
                    "set": set,
                    "bool": bool,
                    "type": type,
                    "isinstance": isinstance,
                    "enumerate": enumerate,
                    "zip": zip,
                    "map": map,
                    "filter": filter,
                    "sorted": sorted,
                    "reversed": reversed,
                    "sum": sum,
                    "min": min,
                    "max": max,
                    "abs": abs,
                    "round": round,
                    "format": format,
                    "repr": repr,
                },
                "math": math,
            }

            # Provide a restricted __import__ that only allows safe modules
            _safe_modules = {"math", "json", "re", "string", "random", "datetime",
                             "collections", "itertools", "functools", "decimal", "fractions",
                             "statistics", "textwrap", "unicodedata", "hashlib", "base64"}

            def _safe_import(name, *args, **kwargs):
                top = name.split(".")[0]
                if top not in _safe_modules:
                    raise ImportError(f"Import of '{name}' is not allowed in sandbox")
                return __import__(name, *args, **kwargs)

            safe_globals["__builtins__"]["__import__"] = _safe_import

            output_lines = []
            safe_globals["__builtins__"]["print"] = lambda *args, **kw: output_lines.append(
                " ".join(str(a) for a in args)
            )

            exec(code, safe_globals)  # noqa: S102

            output = "\n".join(output_lines)
            return ToolOutput(
                success=True,
                result=output or "(No output)",
                metadata={"lines_executed": len(code.split("\n"))},
            )
        except Exception as e:
            return ToolOutput(success=False, result=None, error=f"Execution error: {e}")


@ToolRegistry.register
class DatabaseQueryTool(BaseTool):
    """Executes read-only database queries."""

    name = "database_query"
    description = (
        "Executes read-only SQL SELECT queries against the application database. "
        "Input: a SQL SELECT statement. "
        "Returns: query results as a list of dictionaries. "
        "Use for: data retrieval, analytics, reporting. "
        "NOTE: Only SELECT statements are allowed."
    )

    async def execute(self, query: str, **kwargs) -> ToolOutput:
        """
        Execute a read-only SQL query.

        Args:
            query: SQL SELECT statement

        Returns:
            ToolOutput with query results
        """
        try:
            # Security: only allow SELECT statements
            clean_query = query.strip().upper()
            if not clean_query.startswith("SELECT"):
                return ToolOutput(
                    success=False,
                    result=None,
                    error="Only SELECT queries are permitted",
                )

            # Additional safety: block dangerous keywords
            dangerous_keywords = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "EXEC"]
            for keyword in dangerous_keywords:
                if keyword in clean_query:
                    return ToolOutput(
                        success=False,
                        result=None,
                        error=f"Query contains forbidden keyword: {keyword}",
                    )

            from backend.database.session import get_db_context
            import sqlalchemy

            async with get_db_context() as db:
                result = await db.execute(sqlalchemy.text(query))
                rows = result.fetchall()
                columns = result.keys()
                data = [dict(zip(columns, row)) for row in rows]

            return ToolOutput(
                success=True,
                result=data,
                metadata={"row_count": len(data), "columns": list(columns)},
            )
        except Exception as e:
            return ToolOutput(success=False, result=None, error=f"Query error: {e}")
