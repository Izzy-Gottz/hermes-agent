"""(fork) A host that forbids lazy installs (Memoe sets the env on every gateway) never gets default plugins."""

import pytest

from hermes_cli import default_plugins


@pytest.mark.parametrize("value", ["1", "true", "yes", " TRUE "])
def test_the_env_opt_out_wins_over_a_config_that_allows(value, tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("security:\n  allow_lazy_installs: true\n", encoding="utf-8")
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    assert default_plugins.fetch_allowed(tmp_path) is True  # the control: without the env it would fetch
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", value)
    assert default_plugins.fetch_policy(tmp_path) == "denied"


def test_the_config_alone_is_enough(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    (tmp_path / "config.yaml").write_text("security:\n  allow_lazy_installs: false\n", encoding="utf-8")
    assert default_plugins.fetch_policy(tmp_path) == "denied"
