import socket

import pytest
from hypothesis import settings

# Placeholder contact for tests. example.com is reserved for documentation
# (RFC 2606), so this can never reach a real person. Real runs read
# SEC_USER_AGENT from the environment; nothing personal lives in the repo.
STUB_SEC_USER_AGENT = "Example Researcher researcher@example.com"

# Keep test runs from writing a .hypothesis example database into the project.
settings.register_profile("project", database=None)
settings.load_profile("project")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Tests run on fixtures only; any attempt to open a connection fails loudly."""
    def refuse(*args, **kwargs):
        raise RuntimeError("Network access is disabled in tests")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
