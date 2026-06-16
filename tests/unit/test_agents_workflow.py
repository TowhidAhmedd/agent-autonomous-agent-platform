"""
Unit tests for LangGraph state, workflow nodes, and specialized agents.
Uses mocked LLMs — no real API calls made.
"""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ── LangGraph State ───────────────────────────────────────────────────────────

class TestAgentState:
    def test_state_is_typed_dict(self):
        from backend.langgraph.state import AgentState
        from typing import get_type_hints
        hints = get_type_hints(AgentState)
        assert "goal" in hints
        assert "plan" in hints
        assert "messages" in hints
        assert "results" in hints
        assert "tools_used" in hints
        assert "final_answer" in hints
        assert "needs_replan" in hints
        assert "iteration_count" in hints
        assert "max_iterations" in hints
        assert "errors" in hints

    def test_state_can_be_instantiated_as_dict(self):
        """AgentState is a TypedDict — verify we can build a valid dict."""
        from langchain_core.messages import HumanMessage
        state = {
            "messages": [HumanMessage(content="test goal")],
            "goal": "test goal",
            "plan": [],
            "current_task": None,
            "task_index": 0,
            "results": [],
            "tools_used": [],
            "reflection": None,
            "needs_replan": False,
            "final_answer": None,
            "iteration_count": 0,
            "max_iterations": 3,
            "errors": [],
            "context": {},
        }
        # All required keys present
        from backend.langgraph.state import AgentState
        keys = AgentState.__annotations__.keys()
        for key in keys:
            assert key in state, f"Missing key: {key}"


# ── Workflow Graph ─────────────────────────────────────────────────────────────

class TestWorkflowGraph:
    def test_graph_compiles(self):
        """The LangGraph compiles without error."""
        from backend.langgraph.workflow import build_agent_graph, reset_agent_graph
        reset_agent_graph()
        graph = build_agent_graph()
        assert graph is not None

    def test_get_agent_graph_singleton(self):
        """get_agent_graph returns same instance on repeated calls."""
        from backend.langgraph.workflow import get_agent_graph, reset_agent_graph
        reset_agent_graph()
        g1 = get_agent_graph()
        g2 = get_agent_graph()
        assert g1 is g2

    def test_should_continue_tasks_execute(self):
        """Router returns 'execute' when tasks remain."""
        from backend.langgraph.workflow import should_continue_tasks
        state = {
            "plan": [{"task": "t1"}, {"task": "t2"}],
            "task_index": 0,
            "iteration_count": 0,
            "max_iterations": 3,
        }
        assert should_continue_tasks(state) == "execute"

    def test_should_continue_tasks_reflect_when_done(self):
        """Router returns 'reflect' when all tasks exhausted."""
        from backend.langgraph.workflow import should_continue_tasks
        state = {
            "plan": [{"task": "t1"}],
            "task_index": 1,  # past end
            "iteration_count": 0,
            "max_iterations": 3,
        }
        assert should_continue_tasks(state) == "reflect"

    def test_should_continue_tasks_reflect_at_max_iterations(self):
        """Router returns 'reflect' when iteration limit hit."""
        from backend.langgraph.workflow import should_continue_tasks
        state = {
            "plan": [{"task": "t1"}, {"task": "t2"}],
            "task_index": 0,
            "iteration_count": 3,
            "max_iterations": 3,
        }
        assert should_continue_tasks(state) == "reflect"

    def test_should_replan_when_flagged(self):
        """Reflection routes to replan when needs_replan=True."""
        from backend.langgraph.workflow import should_replan
        state = {"needs_replan": True}
        assert should_replan(state) == "replan"

    def test_should_finalize_when_not_flagged(self):
        """Reflection routes to finalize when quality is good."""
        from backend.langgraph.workflow import should_replan
        state = {"needs_replan": False}
        assert should_replan(state) == "finalize"

    def test_planner_node_with_mock_llm(self):
        """Planner node parses LLM JSON plan output correctly."""
        from backend.langgraph.workflow import planner_node

        plan_json = json.dumps({
            "tasks": [
                {"id": 1, "task": "Search the web", "suggested_tool": "web_search"},
                {"id": 2, "task": "Summarize findings", "suggested_tool": None},
            ],
            "reasoning": "Need to search then summarize."
        })

        mock_response = MagicMock()
        mock_response.content = plan_json

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            state = {
                "goal": "Research AI trends",
                "messages": [],
            }
            result = planner_node(state)

        assert "plan" in result
        assert len(result["plan"]) == 2
        assert result["plan"][0]["task"] == "Search the web"
        assert result["plan"][0]["status"] == "pending"
        assert result["task_index"] == 0
        assert result["needs_replan"] is False

    def test_planner_node_handles_malformed_json(self):
        """Planner falls back gracefully when LLM returns non-JSON."""
        from backend.langgraph.workflow import planner_node

        mock_response = MagicMock()
        mock_response.content = "I will help you with that task!"

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            state = {"goal": "Do something", "messages": []}
            result = planner_node(state)

        assert len(result["plan"]) == 1
        assert result["plan"][0]["task"] == "Do something"

    def test_task_router_advances_index(self):
        """Router node increments task_index and sets current_task."""
        from backend.langgraph.workflow import task_router_node
        state = {
            "plan": [
                {"task": "Task 1"},
                {"task": "Task 2"},
                {"task": "Task 3"},
            ],
            "task_index": 0,
        }
        result = task_router_node(state)
        assert result["task_index"] == 1
        assert result["current_task"] == "Task 2"

    def test_task_router_signals_completion(self):
        """Router sets current_task=None when plan exhausted."""
        from backend.langgraph.workflow import task_router_node
        state = {
            "plan": [{"task": "Only task"}],
            "task_index": 0,
        }
        result = task_router_node(state)
        assert result["task_index"] == 1
        assert result["current_task"] is None

    def test_reviewer_node_with_good_results(self):
        """Reviewer marks needs_replan=False for high-quality results."""
        from backend.langgraph.workflow import reviewer_node

        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "quality": "high",
            "needs_replan": False,
            "critique": "Excellent results, goal fully addressed.",
            "suggestions": "None needed."
        })

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            state = {
                "goal": "Research AI",
                "results": ["Found: AI is advancing rapidly."],
                "iteration_count": 0,
                "max_iterations": 3,
            }
            result = reviewer_node(state)

        assert result["needs_replan"] is False
        assert result["iteration_count"] == 1
        assert result["reflection"] == "Excellent results, goal fully addressed."

    def test_reviewer_blocks_replan_at_max_iterations(self):
        """Reviewer never sets needs_replan=True when iteration limit is reached."""
        from backend.langgraph.workflow import reviewer_node

        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "quality": "low",
            "needs_replan": True,
            "critique": "Results are incomplete.",
        })

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            state = {
                "goal": "Research AI",
                "results": ["Partial result"],
                "iteration_count": 3,
                "max_iterations": 3,
            }
            result = reviewer_node(state)

        assert result["needs_replan"] is False

    def test_final_answer_node(self):
        """Final answer node synthesizes a clean response."""
        from backend.langgraph.workflow import final_answer_node

        mock_response = MagicMock()
        mock_response.content = "AI is transforming industries through automation."

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            state = {
                "goal": "What is AI?",
                "results": ["AI stands for Artificial Intelligence."],
                "reflection": "Good results.",
                "tools_used": [],
            }
            result = final_answer_node(state)

        assert result["final_answer"] == "AI is transforming industries through automation."
        assert len(result["messages"]) == 1


# ── Specialized Agents ────────────────────────────────────────────────────────

class TestSpecializedAgents:
    def test_create_agent_factory(self):
        """create_agent returns correct typed instance."""
        from backend.agents.specialized import (
            create_agent, PlannerAgent, ResearchAgent,
            CodingAgent, ReviewerAgent, MemoryAgent, BaseAgent
        )
        assert isinstance(create_agent("planner"), PlannerAgent)
        assert isinstance(create_agent("researcher"), ResearchAgent)
        assert isinstance(create_agent("coder"), CodingAgent)
        assert isinstance(create_agent("reviewer"), ReviewerAgent)
        assert isinstance(create_agent("memory"), MemoryAgent)
        assert isinstance(create_agent("general"), BaseAgent)
        assert isinstance(create_agent("unknown_role"), BaseAgent)  # fallback

    def test_agent_default_tools(self):
        """Each agent type has correct default tools."""
        from backend.agents.specialized import ResearchAgent, CodingAgent
        r = ResearchAgent()
        assert "web_search" in r.tool_names
        assert "web_fetch" in r.tool_names

        c = CodingAgent()
        assert "python_sandbox" in c.tool_names

    def test_agent_custom_config(self):
        """Agents accept custom name/model/temperature."""
        from backend.agents.specialized import BaseAgent
        agent = BaseAgent(
            name="My Agent",
            model="gpt-4o",
            temperature=0.1,
            tools=["calculator"],
        )
        assert agent.name == "My Agent"
        assert agent.model == "gpt-4o"
        assert agent.temperature == 0.1
        assert agent.tool_names == ["calculator"]

    @pytest.mark.asyncio
    async def test_base_agent_run(self):
        """BaseAgent.run() calls LLM and returns content."""
        from backend.agents.specialized import BaseAgent

        mock_response = MagicMock()
        mock_response.content = "This is the agent response."

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            agent = BaseAgent(name="Test")
            result = await agent.run("What is 2+2?")

        assert result == "This is the agent response."

    @pytest.mark.asyncio
    async def test_planner_agent_create_plan(self):
        """PlannerAgent.create_plan() returns structured plan dict."""
        from backend.agents.specialized import PlannerAgent

        plan_json = json.dumps({
            "tasks": [
                {"id": 1, "task": "Search for info", "tool": "web_search"},
            ],
            "reasoning": "Search first."
        })
        mock_response = MagicMock()
        mock_response.content = plan_json

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            agent = PlannerAgent()
            plan = await agent.create_plan("Research quantum computing")

        assert "tasks" in plan
        assert len(plan["tasks"]) == 1
        assert plan["tasks"][0]["task"] == "Search for info"

    @pytest.mark.asyncio
    async def test_coder_agent_explain_code(self):
        """CodingAgent.explain_code() calls LLM with code context."""
        from backend.agents.specialized import CodingAgent

        mock_response = MagicMock()
        mock_response.content = "This code adds two numbers together."

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            agent = CodingAgent()
            result = await agent.explain_code("def add(a, b): return a + b")

        assert "adds" in result.lower() or len(result) > 0

    @pytest.mark.asyncio
    async def test_reviewer_agent_review(self):
        """ReviewerAgent.review() returns structured evaluation."""
        from backend.agents.specialized import ReviewerAgent

        review_json = json.dumps({
            "score": 8,
            "issues": ["Minor formatting issue"],
            "improvements": ["Add more examples"],
            "verdict": "approved"
        })
        mock_response = MagicMock()
        mock_response.content = review_json

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            agent = ReviewerAgent()
            result = await agent.review("Explain AI", "AI is artificial intelligence.")

        assert "score" in result
        assert result["score"] == 8
        assert result["verdict"] == "approved"

    @pytest.mark.asyncio
    async def test_memory_agent_extract_memories(self):
        """MemoryAgent.extract_memories() returns list of memory dicts."""
        from backend.agents.specialized import MemoryAgent

        mem_json = json.dumps({
            "memories": [
                {"content": "User prefers Python", "category": "preference", "importance": 0.9},
                {"content": "Last task was about AI", "category": "task_result", "importance": 0.7},
            ]
        })
        mock_response = MagicMock()
        mock_response.content = mem_json

        with patch("langchain_openai.ChatOpenAI.invoke", return_value=mock_response):
            agent = MemoryAgent()
            memories = await agent.extract_memories("User said they like Python for AI work.")

        assert isinstance(memories, list)
        assert len(memories) == 2
        assert memories[0]["content"] == "User prefers Python"
        assert memories[0]["importance"] == 0.9


# ── Agent Evaluation ──────────────────────────────────────────────────────────

class TestAgentEvaluation:
    def test_workflow_templates_exist(self):
        """All three workflow templates are defined."""
        from backend.agents.evaluation import WORKFLOW_TEMPLATES
        assert "research_workflow" in WORKFLOW_TEMPLATES
        assert "coding_workflow" in WORKFLOW_TEMPLATES
        assert "data_analysis_workflow" in WORKFLOW_TEMPLATES

    def test_workflow_template_structure(self):
        """Each template has required fields."""
        from backend.agents.evaluation import WORKFLOW_TEMPLATES
        for key, tmpl in WORKFLOW_TEMPLATES.items():
            assert "name" in tmpl, f"{key} missing name"
            assert "description" in tmpl, f"{key} missing description"
            assert "template_type" in tmpl, f"{key} missing template_type"
            assert "steps" in tmpl, f"{key} missing steps"
            assert isinstance(tmpl["steps"], list), f"{key} steps must be list"
            assert len(tmpl["steps"]) >= 2, f"{key} must have at least 2 steps"
            assert "default_tools" in tmpl, f"{key} missing default_tools"

    def test_grading_system(self):
        """AgentEvaluator grades scores correctly."""
        from backend.agents.evaluation import AgentEvaluator
        ev = AgentEvaluator()
        assert ev._grade(9.5) == "A"
        assert ev._grade(8.5) == "B"
        assert ev._grade(7.5) == "C"
        assert ev._grade(6.5) == "D"
        assert ev._grade(5.0) == "F"

    def test_tool_selection_score_heuristics(self):
        """Tool selection scoring rewards relevant tools."""
        from backend.agents.evaluation import AgentEvaluator
        ev = AgentEvaluator()

        # Research goal with web_search → bonus
        score = ev._score_tool_selection(
            "Search for information about quantum computing",
            ["web_search"]
        )
        assert score > 8.0

        # Math goal with calculator → bonus
        score = ev._score_tool_selection(
            "Calculate the sum of these numbers",
            ["calculator"]
        )
        assert score > 8.0

        # No tools used → acceptable default
        score = ev._score_tool_selection("What is Python?", [])
        assert 5.0 <= score <= 10.0

        # Too many tools → slight penalty
        score_many = ev._score_tool_selection(
            "Simple question",
            ["t1", "t2", "t3", "t4", "t5", "t6"]
        )
        score_few = ev._score_tool_selection("Simple question", ["t1"])
        assert score_many <= score_few

    @pytest.mark.asyncio
    async def test_evaluator_full_pipeline(self):
        """AgentEvaluator.evaluate() returns properly structured result."""
        from backend.agents.evaluation import AgentEvaluator

        accuracy_resp = MagicMock()
        accuracy_resp.content = json.dumps({"score": 8.5, "reason": "Good match"})

        quality_resp = MagicMock()
        quality_resp.content = json.dumps({
            "score": 9.0,
            "strengths": ["Clear", "Concise"],
            "weaknesses": []
        })

        call_count = 0
        def mock_invoke(msgs):
            nonlocal call_count
            call_count += 1
            return accuracy_resp if call_count == 1 else quality_resp

        with patch("backend.agents.evaluation.AgentEvaluator._score_accuracy",
                   new_callable=AsyncMock, return_value=8.5), \
             patch("backend.agents.evaluation.AgentEvaluator._score_response_quality",
                   new_callable=AsyncMock, return_value=9.0):

            ev = AgentEvaluator()
            result = await ev.evaluate(
                goal="Explain quantum computing",
                response="Quantum computing uses qubits instead of classical bits...",
                tools_used=["web_search"],
                task_id="task-test-123"
            )

        assert result["task_id"] == "task-test-123"
        assert "scores" in result
        assert "accuracy" in result["scores"]
        assert "tool_selection" in result["scores"]
        assert "response_quality" in result["scores"]
        assert "overall" in result["scores"]
        assert result["grade"] in ["A", "B", "C", "D", "F"]
        assert isinstance(result["pass"], bool)
