"""Unit tests for core configuration and security modules."""
import pytest
from datetime import timedelta


class TestConfig:
    def test_settings_load(self):
        from backend.core.config import settings
        assert settings.APP_NAME == "Autonomous Agent Platform"
        assert settings.ALGORITHM == "HS256"
        assert settings.ACCESS_TOKEN_EXPIRE_MINUTES > 0

    def test_max_upload_size_bytes(self):
        from backend.core.config import settings
        assert settings.max_upload_size_bytes == settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    def test_allowed_origins_is_list(self):
        from backend.core.config import settings
        assert isinstance(settings.ALLOWED_ORIGINS, list)


class TestSecurity:
    def test_password_hash_and_verify(self):
        from backend.core.security import get_password_hash, verify_password
        password = "MySecureP@ss123"
        hashed = get_password_hash(password)
        assert hashed != password
        assert verify_password(password, hashed)
        assert not verify_password("wrongpassword", hashed)

    def test_create_access_token(self):
        from backend.core.security import create_access_token, decode_access_token
        data = {"sub": "user-123", "username": "alice", "email": "alice@example.com"}
        token = create_access_token(data)
        assert isinstance(token, str)
        decoded = decode_access_token(token)
        assert decoded["sub"] == "user-123"
        assert decoded["username"] == "alice"

    def test_decode_invalid_token(self):
        from backend.core.security import decode_access_token
        result = decode_access_token("not.a.valid.token")
        assert result is None

    def test_expired_token_returns_none(self):
        from backend.core.security import create_access_token, decode_access_token
        data = {"sub": "u1", "username": "u", "email": "u@u.com"}
        token = create_access_token(data, expires_delta=timedelta(seconds=-1))
        assert decode_access_token(token) is None

    def test_create_api_key_format(self):
        from backend.core.security import create_api_key
        key = create_api_key()
        assert key.startswith("aap_")
        assert len(key) > 20

    def test_api_key_unique(self):
        from backend.core.security import create_api_key
        keys = {create_api_key() for _ in range(20)}
        assert len(keys) == 20  # All unique


class TestExceptions:
    def test_agent_platform_error(self):
        from backend.core.exceptions import AgentPlatformError
        err = AgentPlatformError("test message", details={"key": "value"})
        assert str(err) == "test message"
        assert err.details == {"key": "value"}

    def test_tool_execution_error(self):
        from backend.core.exceptions import ToolExecutionError
        err = ToolExecutionError("calculator", "division by zero")
        assert err.tool_name == "calculator"
        assert "calculator" in str(err)
        assert "division by zero" in str(err)

    def test_document_processing_error(self):
        from backend.core.exceptions import DocumentProcessingError
        err = DocumentProcessingError("report.pdf", "corrupted file")
        assert err.filename == "report.pdf"
        assert "report.pdf" in str(err)
