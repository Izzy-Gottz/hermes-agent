"""(fork) Keys Memoe's own code reads never reach a command the model runs."""

import pytest

from tools.environments.local import _make_run_env


@pytest.mark.parametrize("name", ["COMPOSIO_API_KEY", "CAPSOLVER_API_KEY", "NOPECHA_API_KEY"])
def test_key_is_stripped_from_the_environment_of_a_command(name, monkeypatch):
    monkeypatch.setenv(name, "secret-value")
    monkeypatch.setenv("HARMLESS_MARKER", "kept")
    env = _make_run_env({})
    assert env.get("HARMLESS_MARKER") == "kept"
    assert name not in env and "secret-value" not in env.values()
