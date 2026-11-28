import pytest

from patienos.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_conversation_db(tmp_path, monkeypatch):
    """Tests never touch the real var/conversations.db."""
    monkeypatch.setenv("CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
