"""Network overrides for play.py / eval_policy.py from a run's network.json."""

from __future__ import annotations

import json

import pytest
from net_args import overrides


def write(tmp_path, net):
    (tmp_path / "network.json").write_text(json.dumps(net))
    return tmp_path


def test_no_network_json_means_defaults(tmp_path):
    assert overrides(tmp_path) == []


def test_default_network_gives_no_overrides(tmp_path):
    d = write(tmp_path, {"actor": {"hidden_dims": [512, 256, 128], "activation": "elu"}, "critic": {}})
    assert overrides(d) == []


def test_checkpoint_path_reads_its_run_folder(tmp_path):
    write(tmp_path, {"actor": {"hidden_dims": [256, 256]}, "critic": {"activation": "relu"}})
    ckpt = tmp_path / "model_1000.pt"
    assert overrides(ckpt) == ["agent.actor.hidden_dims=[256,256]", "agent.critic.activation=relu"]


@pytest.mark.parametrize(
    "cfg",
    [{"hidden_dims": []}, {"hidden_dims": [0]}, {"hidden_dims": [100000]}, {"activation": "rm -rf"}],
)
def test_rejects_unexpected_networks(tmp_path, cfg):
    write(tmp_path, {"actor": cfg})
    with pytest.raises(SystemExit):
        overrides(tmp_path)


def test_cli_prints_nothing_for_default_networks(tmp_path):
    """eval_run.sh reads one override per line; an empty line would reach Hydra as an empty override."""
    import subprocess
    import sys

    from conftest import ROOT

    write(tmp_path, {"actor": {"hidden_dims": [512, 256, 128], "activation": "elu"}})
    r = subprocess.run([sys.executable, str(ROOT / "scripts/studio_rl/net_args.py"), str(tmp_path)],
                       capture_output=True, text=True, check=True)
    assert r.stdout == ""
