"""
Integration tests for FastAPI endpoints.
Uses SQLite in-memory DB via conftest fixtures.
"""
import time
import pytest


# ── Helpers ────────────────────────────────────────────────────────────────────

def unique(prefix="u"):
    return f"{prefix}_{int(time.time() * 1000) % 9999999}"


def register_and_login(client, prefix="user"):
    uname = unique(prefix)
    reg = client.post("/api/auth/register", json={
        "username": uname,
        "email": f"{uname}@example.com",
        "password": "Pass123!@#secure",
    })
    if reg.status_code != 201:
        return None, None, None
    login = client.post("/api/auth/login", json={
        "username": uname, "password": "Pass123!@#secure"
    })
    if login.status_code != 200:
        return None, None, None
    return login.json()["access_token"], uname, reg.json()["id"]


def auth(token):
    return {"Authorization": f"Bearer {token}"}


# ── Health ─────────────────────────────────────────────────────────────────────

class TestHealth:
    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert "status" in r.json()
        assert "version" in r.json()

    def test_root(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "docs" in r.json()


# ── Auth ───────────────────────────────────────────────────────────────────────

class TestAuth:
    def test_register_success(self, client):
        uname = unique("reg")
        r = client.post("/api/auth/register", json={
            "username": uname,
            "email": f"{uname}@test.com",
            "password": "SecurePass123!",
        })
        assert r.status_code == 201
        data = r.json()
        assert data["username"] == uname
        assert "id" in data
        assert "hashed_password" not in data

    def test_register_duplicate_username(self, client):
        uname = unique("dup")
        payload = {"username": uname, "email": f"{uname}@t.com", "password": "Pass123!@#ok"}
        assert client.post("/api/auth/register", json=payload).status_code == 201
        assert client.post("/api/auth/register", json=payload).status_code == 409

    def test_register_invalid_email(self, client):
        r = client.post("/api/auth/register", json={
            "username": "u123", "email": "not-email", "password": "Pass123!!"
        })
        assert r.status_code == 422

    def test_register_short_password(self, client):
        r = client.post("/api/auth/register", json={
            "username": "u456", "email": "x@y.com", "password": "short"
        })
        assert r.status_code == 422

    def test_login_success(self, client):
        uname = unique("login")
        client.post("/api/auth/register", json={
            "username": uname, "email": f"{uname}@t.com", "password": "MyPass123!"
        })
        r = client.post("/api/auth/login", json={"username": uname, "password": "MyPass123!"})
        assert r.status_code == 200
        data = r.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert data["username"] == uname

    def test_login_wrong_password(self, client):
        uname = unique("wp")
        client.post("/api/auth/register", json={
            "username": uname, "email": f"{uname}@t.com", "password": "RightPass123!"
        })
        r = client.post("/api/auth/login", json={"username": uname, "password": "Wrong!!"})
        assert r.status_code == 401

    def test_login_nonexistent_user(self, client):
        r = client.post("/api/auth/login", json={"username": "nobody_xyz", "password": "x"})
        assert r.status_code == 401

    def test_me_no_token(self, client):
        r = client.get("/api/auth/me")
        assert r.status_code == 403

    def test_me_bad_token(self, client):
        r = client.get("/api/auth/me", headers={"Authorization": "Bearer bad.token"})
        assert r.status_code == 401

    def test_me_valid(self, client):
        token, uname, _ = register_and_login(client, "me")
        assert token, "Registration/login failed"
        r = client.get("/api/auth/me", headers=auth(token))
        assert r.status_code == 200
        assert r.json()["username"] == uname

    def test_api_key_rotate(self, client):
        token, _, _ = register_and_login(client, "rotkey")
        assert token
        r = client.post("/api/auth/api-key/rotate", headers=auth(token))
        assert r.status_code == 200
        assert r.json().get("api_key", "").startswith("aap_")


# ── Agents ─────────────────────────────────────────────────────────────────────

class TestAgents:
    def test_list_no_auth(self, client):
        assert client.get("/api/agents").status_code == 403

    def test_create_and_list(self, client):
        token, _, _ = register_and_login(client, "agcreate")
        assert token
        h = auth(token)

        r = client.post("/api/agents", json={
            "name": "Research Bot",
            "role": "researcher",
            "tools": ["web_search", "calculator"],
            "temperature": 0.5,
            "description": "A research agent",
        }, headers=h)
        assert r.status_code == 201
        data = r.json()
        assert data["name"] == "Research Bot"
        assert data["role"] == "researcher"
        agent_id = data["id"]

        r2 = client.get("/api/agents", headers=h)
        assert r2.status_code == 200
        ids = [a["id"] for a in r2.json()]
        assert agent_id in ids

    def test_create_invalid_role(self, client):
        token, _, _ = register_and_login(client, "badrole")
        assert token
        r = client.post("/api/agents", json={
            "name": "X", "role": "hacker", "tools": []
        }, headers=auth(token))
        assert r.status_code == 422

    def test_create_invalid_tool(self, client):
        token, _, _ = register_and_login(client, "badtool")
        assert token
        r = client.post("/api/agents", json={
            "name": "X", "role": "general", "tools": ["nonexistent_xyz_tool"]
        }, headers=auth(token))
        assert r.status_code == 400

    def test_get_agent(self, client):
        token, _, _ = register_and_login(client, "getagent")
        assert token
        h = auth(token)
        cr = client.post("/api/agents", json={"name": "Fetcher", "role": "general", "tools": []}, headers=h)
        assert cr.status_code == 201
        agent_id = cr.json()["id"]

        gr = client.get(f"/api/agents/{agent_id}", headers=h)
        assert gr.status_code == 200
        assert gr.json()["id"] == agent_id

    def test_update_agent(self, client):
        token, _, _ = register_and_login(client, "updat")
        assert token
        h = auth(token)
        cr = client.post("/api/agents", json={"name": "Old Name", "role": "general", "tools": []}, headers=h)
        assert cr.status_code == 201
        agent_id = cr.json()["id"]

        ur = client.put(f"/api/agents/{agent_id}", json={
            "name": "New Name", "role": "coder", "tools": ["python_sandbox"], "temperature": 0.3
        }, headers=h)
        assert ur.status_code == 200
        assert ur.json()["name"] == "New Name"

    def test_delete_agent(self, client):
        token, _, _ = register_and_login(client, "delag")
        assert token
        h = auth(token)
        cr = client.post("/api/agents", json={"name": "ToDelete", "role": "general", "tools": []}, headers=h)
        assert cr.status_code == 201
        agent_id = cr.json()["id"]

        assert client.delete(f"/api/agents/{agent_id}", headers=h).status_code == 204
        assert client.get(f"/api/agents/{agent_id}", headers=h).status_code == 404

    def test_cross_user_isolation(self, client):
        """User A cannot access User B's agent."""
        tokenA, _, _ = register_and_login(client, "userA")
        tokenB, _, _ = register_and_login(client, "userB")
        assert tokenA and tokenB

        cr = client.post("/api/agents", json={"name": "Private", "role": "general", "tools": []},
                         headers=auth(tokenA))
        agent_id = cr.json()["id"]

        assert client.get(f"/api/agents/{agent_id}", headers=auth(tokenB)).status_code == 403

    def test_list_available_tools(self, client):
        token, _, _ = register_and_login(client, "tools")
        assert token
        r = client.get("/api/agents/tools/available", headers=auth(token))
        assert r.status_code == 200
        names = [t["name"] for t in r.json()["tools"]]
        for expected in ["calculator", "web_search", "python_sandbox"]:
            assert expected in names


# ── Tasks / History ────────────────────────────────────────────────────────────

class TestTasks:
    def test_history_no_auth(self, client):
        assert client.get("/api/tasks/history").status_code == 403

    def test_history_empty(self, client):
        token, _, _ = register_and_login(client, "hist")
        assert token
        r = client.get("/api/tasks/history", headers=auth(token))
        assert r.status_code == 200
        assert r.json() == []

    def test_history_invalid_status(self, client):
        token, _, _ = register_and_login(client, "badst")
        assert token
        r = client.get("/api/tasks/history?status=badvalue", headers=auth(token))
        assert r.status_code == 400

    def test_get_nonexistent_task(self, client):
        token, _, _ = register_and_login(client, "notask")
        assert token
        r = client.get("/api/tasks/00000000-0000-0000-0000-000000000000", headers=auth(token))
        assert r.status_code == 404


# ── Analytics ──────────────────────────────────────────────────────────────────

class TestAnalytics:
    def test_analytics_no_auth(self, client):
        assert client.get("/api/analytics").status_code == 403

    def test_analytics_empty(self, client):
        token, _, _ = register_and_login(client, "anl")
        assert token
        r = client.get("/api/analytics", headers=auth(token))
        assert r.status_code == 200
        data = r.json()
        assert "total_tasks" in data
        assert "total_tokens" in data
        assert "total_cost" in data
        assert data["total_tasks"] == 0

    def test_analytics_structure(self, client):
        token, _, _ = register_and_login(client, "anlst")
        assert token
        r = client.get("/api/analytics", headers=auth(token))
        assert r.status_code == 200
        data = r.json()
        assert "avg_execution_ms" in data
        assert "tasks_by_status" in data
        assert isinstance(data["tasks_by_status"], dict)


# ── Documents ──────────────────────────────────────────────────────────────────

class TestDocuments:
    def test_list_no_auth(self, client):
        assert client.get("/api/documents").status_code == 403

    def test_list_empty(self, client):
        token, _, _ = register_and_login(client, "docs")
        assert token
        r = client.get("/api/documents", headers=auth(token))
        assert r.status_code == 200
        assert r.json() == []

    def test_upload_unsupported_type(self, client):
        token, _, _ = register_and_login(client, "upldtype")
        assert token
        r = client.post(
            "/api/documents/upload",
            files={"file": ("test.exe", b"binary data", "application/octet-stream")},
            headers=auth(token),
        )
        assert r.status_code == 415

    def test_upload_txt(self, client):
        token, _, _ = register_and_login(client, "upldtxt")
        assert token
        content = b"This is a test document with some content for RAG indexing. " * 20
        r = client.post(
            "/api/documents/upload",
            files={"file": ("test_doc.txt", content, "text/plain")},
            headers=auth(token),
        )
        assert r.status_code == 201
        data = r.json()
        assert data["original_filename"] == "test_doc.txt"
        assert data["file_type"] == "txt"
        assert data["chunk_count"] > 0

    def test_upload_and_list(self, client):
        token, _, _ = register_and_login(client, "upllist")
        assert token
        h = auth(token)
        content = b"Knowledge base content. " * 50
        client.post("/api/documents/upload",
                    files={"file": ("kb.txt", content, "text/plain")}, headers=h)

        r = client.get("/api/documents", headers=h)
        assert r.status_code == 200
        assert len(r.json()) >= 1

    def test_get_document(self, client):
        token, _, _ = register_and_login(client, "getdoc")
        assert token
        h = auth(token)
        content = b"Some document content here. " * 30
        cr = client.post("/api/documents/upload",
                         files={"file": ("getme.txt", content, "text/plain")}, headers=h)
        assert cr.status_code == 201
        doc_id = cr.json()["id"]

        gr = client.get(f"/api/documents/{doc_id}", headers=h)
        assert gr.status_code == 200
        assert gr.json()["id"] == doc_id

    def test_delete_document(self, client):
        token, _, _ = register_and_login(client, "deldoc")
        assert token
        h = auth(token)
        content = b"Delete me content. " * 30
        cr = client.post("/api/documents/upload",
                         files={"file": ("deleteme.txt", content, "text/plain")}, headers=h)
        assert cr.status_code == 201
        doc_id = cr.json()["id"]

        dr = client.delete(f"/api/documents/{doc_id}", headers=h)
        assert dr.status_code == 204

        assert client.get(f"/api/documents/{doc_id}", headers=h).status_code == 404

    def test_cross_user_doc_isolation(self, client):
        tokenA, _, _ = register_and_login(client, "docA")
        tokenB, _, _ = register_and_login(client, "docB")
        assert tokenA and tokenB
        content = b"Private document. " * 30
        cr = client.post("/api/documents/upload",
                         files={"file": ("private.txt", content, "text/plain")},
                         headers=auth(tokenA))
        assert cr.status_code == 201
        doc_id = cr.json()["id"]
        assert client.get(f"/api/documents/{doc_id}", headers=auth(tokenB)).status_code == 403


# ── Workflow Templates ─────────────────────────────────────────────────────────

class TestWorkflows:
    def test_list_templates_no_auth(self, client):
        assert client.get("/api/workflows/templates").status_code == 403

    def test_list_templates(self, client):
        token, _, _ = register_and_login(client, "wflist")
        assert token
        r = client.get("/api/workflows/templates", headers=auth(token))
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        assert len(data) >= 3
        keys = [t["key"] for t in data]
        assert "research_workflow" in keys
        assert "coding_workflow" in keys
        assert "data_analysis_workflow" in keys

    def test_get_template_by_key(self, client):
        token, _, _ = register_and_login(client, "wfget")
        assert token
        h = auth(token)
        r = client.get("/api/workflows/templates/research_workflow", headers=h)
        assert r.status_code == 200
        data = r.json()
        assert data["key"] == "research_workflow"
        assert data["name"] == "Research Workflow"
        assert isinstance(data["steps"], list)
        assert len(data["steps"]) > 0
        assert isinstance(data["default_tools"], list)

    def test_get_coding_template(self, client):
        token, _, _ = register_and_login(client, "wfcode")
        assert token
        r = client.get("/api/workflows/templates/coding_workflow", headers=auth(token))
        assert r.status_code == 200
        data = r.json()
        assert "python_sandbox" in data["default_tools"]

    def test_get_unknown_template(self, client):
        token, _, _ = register_and_login(client, "wfunk")
        assert token
        r = client.get("/api/workflows/templates/nonexistent_workflow", headers=auth(token))
        assert r.status_code == 404
