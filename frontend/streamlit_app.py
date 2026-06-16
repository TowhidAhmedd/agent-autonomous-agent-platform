"""
Autonomous Agent Platform — Streamlit Dashboard

Professional multi-page UI with:
- Chat interface with reasoning steps
- Agent Manager
- Knowledge Base
- Execution History
- Analytics dashboard
"""
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ── Config ────────────────────────────────────────────────────────────────────

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")
st.set_page_config(
    page_title="Autonomous Agent Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State Init ─────────────────────────────────────────────────────────

def init_session():
    defaults = {
        "auth_token": None,
        "user_id": None,
        "username": None,
        "chat_messages": [],
        "current_page": "Chat",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()

# ── API helpers ────────────────────────────────────────────────────────────────

def api_headers():
    headers = {"Content-Type": "application/json"}
    if st.session_state.auth_token:
        headers["Authorization"] = f"Bearer {st.session_state.auth_token}"
    return headers


def api_get(path: str) -> Optional[Dict]:
    try:
        r = requests.get(f"{API_BASE}{path}", headers=api_headers(), timeout=30)
        if r.status_code == 200:
            return r.json()
        elif r.status_code == 401:
            st.session_state.auth_token = None
            st.error("Session expired. Please log in again.")
        else:
            st.error(f"API error {r.status_code}: {r.json().get('detail', 'Unknown error')}")
    except requests.ConnectionError:
        st.error("⚠️ Cannot connect to backend. Is the server running on port 8000?")
    except Exception as e:
        st.error(f"Request failed: {e}")
    return None


def api_post(path: str, data: Dict = None, files=None) -> Optional[Dict]:
    try:
        headers = api_headers()
        if files:
            headers.pop("Content-Type", None)
            r = requests.post(f"{API_BASE}{path}", headers=headers, files=files, timeout=60)
        else:
            r = requests.post(f"{API_BASE}{path}", headers=headers, json=data, timeout=120)
        if r.status_code in (200, 201):
            return r.json()
        elif r.status_code == 401:
            st.session_state.auth_token = None
            st.error("Session expired.")
        else:
            st.error(f"API error {r.status_code}: {r.json().get('detail', 'Unknown error')}")
    except requests.ConnectionError:
        st.error("⚠️ Cannot connect to backend.")
    except Exception as e:
        st.error(f"Request failed: {e}")
    return None


def api_delete(path: str) -> bool:
    try:
        r = requests.delete(f"{API_BASE}{path}", headers=api_headers(), timeout=30)
        return r.status_code == 204
    except Exception as e:
        st.error(f"Delete failed: {e}")
        return False

# ── CSS Styling ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #262d42);
        border: 1px solid #2d3561;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 6px 0;
    }
    .metric-value { font-size: 28px; font-weight: 700; color: #7c9ef8; }
    .metric-label { font-size: 13px; color: #8899aa; margin-top: 4px; }
    .agent-card {
        background: #1a1f2e;
        border: 1px solid #2d3561;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 8px 0;
    }
    .step-box {
        background: #131821;
        border-left: 3px solid #4c6ef5;
        border-radius: 4px;
        padding: 8px 12px;
        margin: 4px 0;
        font-size: 13px;
        color: #c9d1d9;
    }
    .tool-badge {
        background: #1c2a4a;
        border: 1px solid #4c6ef5;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 12px;
        color: #7c9ef8;
        display: inline-block;
        margin: 2px;
    }
    .success-box {
        background: #0d2118;
        border: 1px solid #2ea043;
        border-radius: 8px;
        padding: 12px 16px;
        color: #56d364;
    }
    .error-box {
        background: #2d1117;
        border: 1px solid #f85149;
        border-radius: 8px;
        padding: 12px 16px;
        color: #ffa198;
    }
</style>
""", unsafe_allow_html=True)

# ── Auth Pages ─────────────────────────────────────────────────────────────────

def render_login():
    st.markdown("## 🔐 Login to Agent Platform")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)
            if submitted:
                result = api_post("/api/auth/login", {"username": username, "password": password})
                if result:
                    st.session_state.auth_token = result["access_token"]
                    st.session_state.user_id = result["user_id"]
                    st.session_state.username = result["username"]
                    st.success("✅ Logged in!")
                    st.rerun()

        st.divider()
        st.markdown("**Don't have an account?**")
        with st.expander("Register"):
            with st.form("register_form"):
                new_user = st.text_input("Username", key="reg_user")
                new_email = st.text_input("Email", key="reg_email")
                new_pass = st.text_input("Password (min 8 chars)", type="password", key="reg_pass")
                reg_submitted = st.form_submit_button("Register", use_container_width=True)
                if reg_submitted:
                    result = api_post("/api/auth/register", {
                        "username": new_user, "email": new_email, "password": new_pass
                    })
                    if result:
                        st.success("✅ Account created! Please log in.")

# ── Sidebar ────────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🤖 Agent Platform")
        st.markdown(f"👤 **{st.session_state.username}**")
        st.divider()

        pages = ["💬 Chat", "⚙️ Agent Manager", "📚 Knowledge Base", "📋 History", "📊 Analytics"]
        icons = ["💬", "⚙️", "📚", "📋", "📊"]

        for page in pages:
            if st.button(page, use_container_width=True, key=f"nav_{page}"):
                st.session_state.current_page = page.split(" ", 1)[1]
                st.rerun()

        st.divider()
        # Health check
        try:
            health = requests.get(f"{API_BASE}/health", timeout=3).json()
            status_icon = "🟢" if health.get("status") == "healthy" else "🟡"
            st.markdown(f"{status_icon} **Backend**: {health.get('status', 'unknown').title()}")
            services = health.get("services", {})
            for svc, val in services.items():
                icon = "✅" if val != "none" else "⚪"
                st.markdown(f"{icon} {svc.title()}: {val}")
        except Exception:
            st.markdown("🔴 **Backend**: Offline")

        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            for key in ["auth_token", "user_id", "username", "chat_messages"]:
                st.session_state[key] = None if key != "chat_messages" else []
            st.rerun()

# ── Page: Chat ─────────────────────────────────────────────────────────────────

def render_chat():
    st.markdown("## 💬 Chat with Your Agent")

    # Settings row
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    with col1:
        agents_data = api_get("/api/agents") or []
        agent_options = {"Default (Auto)": None}
        agent_options.update({a["name"]: a["id"] for a in agents_data})
        selected_agent_name = st.selectbox("Agent", list(agent_options.keys()))
        selected_agent_id = agent_options[selected_agent_name]
    with col2:
        use_rag = st.toggle("📚 Use Knowledge Base", value=False)
    with col3:
        model = st.selectbox("Model", ["gpt-4-turbo-preview", "gpt-4o", "gpt-3.5-turbo"])
    with col4:
        max_iter = st.number_input("Max Iterations", min_value=1, max_value=10, value=3)

    st.divider()

    # Chat history display
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_messages:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.write(msg["content"])
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.write(msg["content"])

                    # Show reasoning steps if available
                    if msg.get("steps"):
                        with st.expander(f"🔍 Reasoning Steps ({len(msg['steps'])})"):
                            for step in msg["steps"]:
                                st.markdown(
                                    f'<div class="step-box">Step {step["step"]}: {step["content"]}</div>',
                                    unsafe_allow_html=True,
                                )

                    # Show tools used
                    if msg.get("tools_used"):
                        tools_html = " ".join(
                            f'<span class="tool-badge">🔧 {t}</span>'
                            for t in msg["tools_used"]
                        )
                        st.markdown(tools_html, unsafe_allow_html=True)

                    # Feedback buttons
                    if msg.get("task_id"):
                        fcol1, fcol2, _ = st.columns([1, 1, 8])
                        with fcol1:
                            if st.button("👍", key=f"pos_{msg['task_id']}"):
                                api_post("/api/feedback", {
                                    "task_id": msg["task_id"],
                                    "feedback_type": "positive",
                                    "score": 5.0,
                                })
                                st.toast("Thanks for the feedback! 👍")
                        with fcol2:
                            if st.button("👎", key=f"neg_{msg['task_id']}"):
                                api_post("/api/feedback", {
                                    "task_id": msg["task_id"],
                                    "feedback_type": "negative",
                                    "score": 1.0,
                                })
                                st.toast("Thanks for the feedback! 👎")

    # Input
    if goal := st.chat_input("Describe what you want the agent to do..."):
        st.session_state.chat_messages.append({"role": "user", "content": goal})

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🧠 Agent is thinking..."):
                result = api_post("/api/agent/run", {
                    "goal": goal,
                    "agent_id": selected_agent_id,
                    "use_rag": use_rag,
                    "model": model,
                    "max_iterations": max_iter,
                })

            if result:
                st.write(result["final_answer"])
                tokens = result.get("token_usage", {})
                cost = result.get("estimated_cost", 0)
                exec_ms = result.get("execution_time_ms", 0)
                st.caption(
                    f"⏱ {exec_ms}ms | "
                    f"🔤 {tokens.get('total', 0):,} tokens | "
                    f"💰 ${cost:.5f}"
                )

                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": result["final_answer"],
                    "steps": result.get("steps", []),
                    "tools_used": result.get("tools_used", []),
                    "task_id": result.get("task_id"),
                })
                st.rerun()

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_messages = []
        st.rerun()

# ── Page: Agent Manager ────────────────────────────────────────────────────────

def render_agent_manager():
    st.markdown("## ⚙️ Agent Manager")

    # Available tools
    tools_data = api_get("/api/agents/tools/available")
    available_tools = [t["name"] for t in (tools_data or {}).get("tools", [])]

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### Create Agent")
        with st.form("create_agent"):
            name = st.text_input("Agent Name", placeholder="My Research Agent")
            role = st.selectbox("Role", ["general", "planner", "researcher", "coder", "reviewer", "memory"])
            description = st.text_area("Description", max_chars=300)
            tools = st.multiselect("Tools", available_tools)
            model = st.selectbox("Model", ["", "gpt-4-turbo-preview", "gpt-4o", "gpt-3.5-turbo"])
            temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
            system_prompt = st.text_area("Custom System Prompt (optional)", max_chars=2000)
            submitted = st.form_submit_button("Create Agent", use_container_width=True)

            if submitted and name:
                result = api_post("/api/agents", {
                    "name": name,
                    "role": role,
                    "description": description,
                    "tools": tools,
                    "model": model or None,
                    "temperature": temperature,
                    "system_prompt": system_prompt or None,
                })
                if result:
                    st.success(f"✅ Agent '{name}' created!")
                    st.rerun()

    with col2:
        st.markdown("### Your Agents")
        agents = api_get("/api/agents") or []

        if not agents:
            st.info("No agents yet. Create one to get started!")
        else:
            for agent in agents:
                with st.expander(f"🤖 {agent['name']} — {agent['role'].title()}"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.write(f"**Description:** {agent.get('description') or '—'}")
                        st.write(f"**Model:** {agent.get('model') or 'Default'}")
                        st.write(f"**Temperature:** {agent['temperature']}")
                    with c2:
                        st.write("**Tools:**")
                        if agent.get("tools"):
                            for t in agent["tools"]:
                                st.markdown(
                                    f'<span class="tool-badge">🔧 {t}</span>',
                                    unsafe_allow_html=True,
                                )
                        else:
                            st.write("None")
                    if st.button("🗑️ Delete", key=f"del_agent_{agent['id']}"):
                        if api_delete(f"/api/agents/{agent['id']}"):
                            st.success("Deleted!")
                            st.rerun()

# ── Page: Knowledge Base ───────────────────────────────────────────────────────

def render_knowledge_base():
    st.markdown("## 📚 Knowledge Base")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["pdf", "txt", "md", "docx"],
            help="Supported: PDF, TXT, Markdown, DOCX",
        )
        if uploaded_file:
            if st.button("📤 Upload & Index", use_container_width=True):
                with st.spinner("Indexing document..."):
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    result = api_post("/api/documents/upload", files=files)
                    if result:
                        st.success(f"✅ Indexed '{result['original_filename']}' — {result['chunk_count']} chunks")
                        st.rerun()

    with col2:
        st.markdown("### Query Knowledge Base")
        with st.form("rag_query"):
            query = st.text_area("Ask a question", placeholder="What does the document say about...")
            top_k = st.slider("Top results", 1, 10, 5)
            q_submitted = st.form_submit_button("🔍 Search", use_container_width=True)
            if q_submitted and query:
                results = api_post("/api/documents/query", {"query": query, "top_k": top_k})
                if results:
                    st.markdown(f"**Found {results['total_results']} relevant chunks:**")
                    for i, r in enumerate(results["results"], 1):
                        with st.expander(f"Result {i} — Score: {r.get('score', 0):.3f}"):
                            st.write(r.get("text", ""))

    st.divider()
    st.markdown("### Indexed Documents")
    docs = api_get("/api/documents") or []

    if not docs:
        st.info("No documents uploaded yet.")
    else:
        for doc in docs:
            with st.expander(f"📄 {doc['original_filename']} — {doc['chunk_count']} chunks"):
                c1, c2 = st.columns(2)
                with c1:
                    st.write(f"**Type:** {doc['file_type'].upper()}")
                    st.write(f"**Size:** {doc['file_size']:,} bytes")
                    st.write(f"**Indexed:** {'✅' if doc['is_indexed'] else '⏳'}")
                    st.write(f"**Uploaded:** {doc['created_at'][:10]}")
                with c2:
                    if doc.get("content_preview"):
                        st.write("**Preview:**")
                        st.caption(doc["content_preview"][:200] + "...")
                if st.button("🗑️ Delete", key=f"del_doc_{doc['id']}"):
                    if api_delete(f"/api/documents/{doc['id']}"):
                        st.success("Deleted!")
                        st.rerun()

# ── Page: History ──────────────────────────────────────────────────────────────

def render_history():
    st.markdown("## 📋 Execution History")

    col1, col2 = st.columns([2, 1])
    with col1:
        status_filter = st.selectbox(
            "Filter by status",
            ["All", "completed", "failed", "running", "pending"],
        )
    with col2:
        limit = st.number_input("Results per page", min_value=5, max_value=100, value=20)

    path = f"/api/tasks/history?limit={limit}"
    if status_filter != "All":
        path += f"&status={status_filter}"

    tasks = api_get(path) or []

    if not tasks:
        st.info("No tasks found.")
        return

    for task in tasks:
        status_icons = {
            "completed": "✅", "failed": "❌", "running": "⏳", "pending": "🕐", "cancelled": "🚫"
        }
        icon = status_icons.get(task["status"], "❓")
        title = task.get("title", task["goal"])[:80]

        with st.expander(f"{icon} {title} — {task['created_at'][:10]}"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Status", task["status"].title())
                st.metric("Tokens", f"{task.get('total_tokens', 0):,}")
            with c2:
                st.metric("Cost", f"${task.get('estimated_cost', 0):.5f}")
                exec_ms = task.get("execution_time_ms") or 0
                st.metric("Time", f"{exec_ms/1000:.1f}s")
            with c3:
                tools = task.get("tools_used") or []
                st.write("**Tools:**", ", ".join(tools) if tools else "None")

            if task.get("result"):
                st.markdown("**Result:**")
                st.markdown(
                    f'<div class="success-box">{task["result"][:600]}</div>',
                    unsafe_allow_html=True,
                )

            if task.get("error"):
                st.markdown(
                    f'<div class="error-box">❌ {task["error"]}</div>',
                    unsafe_allow_html=True,
                )

            if task.get("steps"):
                with st.expander(f"🔍 Steps ({len(task['steps'])})"):
                    for step in task["steps"]:
                        st.markdown(
                            f'<div class="step-box">Step {step["step"]}: {step["content"]}</div>',
                            unsafe_allow_html=True,
                        )

# ── Page: Analytics ────────────────────────────────────────────────────────────

def render_analytics():
    st.markdown("## 📊 Analytics & Usage")

    analytics = api_get("/api/analytics")
    if not analytics:
        st.info("No analytics data available yet.")
        return

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{analytics['total_tasks']}</div>
            <div class="metric-label">Total Tasks</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{analytics['total_tokens']:,}</div>
            <div class="metric-label">Total Tokens</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${analytics['total_cost']:.4f}</div>
            <div class="metric-label">Total Cost</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        avg_s = analytics['avg_execution_ms'] / 1000
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_s:.1f}s</div>
            <div class="metric-label">Avg Execution</div>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # Status breakdown chart
    tasks_by_status = analytics.get("tasks_by_status", {})
    if tasks_by_status:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(
                names=list(tasks_by_status.keys()),
                values=list(tasks_by_status.values()),
                title="Tasks by Status",
                color_discrete_sequence=px.colors.qualitative.Set3,
                hole=0.4,
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="white",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            tasks_history = api_get("/api/tasks/history?limit=50") or []
            if tasks_history:
                df = pd.DataFrame([
                    {
                        "date": t["created_at"][:10],
                        "tokens": t.get("total_tokens", 0),
                        "cost": t.get("estimated_cost", 0),
                        "status": t["status"],
                    }
                    for t in tasks_history
                ])
                fig2 = px.bar(
                    df.groupby("date")["tokens"].sum().reset_index(),
                    x="date",
                    y="tokens",
                    title="Daily Token Usage",
                    color_discrete_sequence=["#4c6ef5"],
                )
                fig2.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(14,17,23,0.8)",
                    font_color="white",
                )
                st.plotly_chart(fig2, use_container_width=True)

    # Workflow templates
    st.divider()
    st.markdown("### 🗂️ Workflow Templates")
    templates = {
        "🔍 Research": "research_workflow",
        "💻 Coding": "coding_workflow",
        "📈 Data Analysis": "data_analysis_workflow",
    }
    cols = st.columns(len(templates))
    template_info = {
        "🔍 Research": "Deep research on any topic using web search and synthesis",
        "💻 Coding": "Generate, test, and explain code for any programming task",
        "📈 Data Analysis": "Analyze data, compute statistics, and produce insights",
    }
    for i, (label, key) in enumerate(templates.items()):
        with cols[i]:
            st.markdown(f"**{label}**")
            st.caption(template_info[label])
            if st.button(f"Use {label}", key=f"tmpl_{key}"):
                st.session_state.current_page = "Chat"
                st.rerun()

# ── Main Router ────────────────────────────────────────────────────────────────

def main():
    if not st.session_state.auth_token:
        render_login()
        return

    render_sidebar()

    page = st.session_state.get("current_page", "Chat")
    if page == "Chat":
        render_chat()
    elif page == "Agent Manager":
        render_agent_manager()
    elif page == "Knowledge Base":
        render_knowledge_base()
    elif page == "History":
        render_history()
    elif page == "Analytics":
        render_analytics()
    else:
        render_chat()


if __name__ == "__main__":
    main()
