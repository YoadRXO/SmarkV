import json

import pytest
from typer.testing import CliRunner

from smarkv import config, paths
from smarkv.cli import app

runner = CliRunner()


def test_config_roundtrip_only_saves_changes():
    cfg = config.set_value(config.load(), "ram_limit_gb", "12")
    config.save(cfg)
    assert json.loads(paths.config_file().read_text()) == {"ram_limit_gb": 12.0}
    assert config.load().ram_limit_gb == 12.0


def test_config_rejects_bad_values():
    with pytest.raises(KeyError):
        config.set_value(config.Config(), "nope", "1")
    with pytest.raises(ValueError):
        config.set_value(config.Config(), "cpu_threads", "many")
    with pytest.raises(ValueError):
        config.set_value(config.Config(), "ram_limit_gb", "-1")


def test_config_ignores_unknown_keys_from_future_versions():
    paths.config_file().parent.mkdir(parents=True)
    paths.config_file().write_text('{"cpu_threads": 4, "from_the_future": true}')
    assert config.load().cpu_threads == 4


def test_cli_doctor():
    r = runner.invoke(app, ["doctor"])
    assert r.exit_code == 0, r.output
    assert "Profile" in r.output


def test_cli_models_list():
    r = runner.invoke(app, ["models", "list"])
    assert r.exit_code == 0, r.output
    assert "brain-moe" in r.output


def test_cli_config_set_and_show():
    assert runner.invoke(app, ["config", "set", "cpu_threads", "6"]).exit_code == 0
    r = runner.invoke(app, ["config", "show"])
    assert r.exit_code == 0
    assert "6" in r.output
    assert runner.invoke(app, ["config", "set", "bogus", "1"]).exit_code == 1


def test_cli_unknown_model():
    r = runner.invoke(app, ["models", "download", "nope", "-y"])
    assert r.exit_code == 1
