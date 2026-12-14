"""The studio's training option schema: validation, the train.py arguments it builds, and its stated defaults."""

from __future__ import annotations

import json

import pytest
import train_options as t
from conftest import ROOT
from errors import StudioError


def defaults() -> dict:
    return t.check_train_opts({})


def test_defaults_validate_and_produce_no_overrides():
    p = defaults()
    args, env = t.train_args(p, start=0, warm=False)
    assert args == [t.STUDIO_RUNNER]
    stop_env = {"STUDIO_EARLY_STOP"} if p["stop_early"] else set()
    assert set(env) == stop_env


def test_changed_settings_become_overrides():
    p = defaults()
    o = next(o for o in t.TRAIN_OPTS if o.get("paths") and o["kind"] == "float" and "factor" not in o)
    p[o["key"]] = o["min"] if o["default"] != o["min"] else o["max"]
    p = t.check_train_opts(p)
    args, _ = t.train_args(p, start=0, warm=False)
    for path in o["paths"]:
        assert f"{path}={t.hydra_value(float(p[o['key']]))}" in args
    assert t.changed_settings(p)[0]["key"] == o["key"]


def test_network_dims_become_a_list():
    p = defaults()
    p["actor_dims"] = "256 x 128"
    p = t.check_train_opts(p)
    assert p["actor_dims"] == "256, 128"
    args, _ = t.train_args(p, start=0, warm=False)
    assert any(a.endswith("hidden_dims=[256,128]") for a in args)


@pytest.mark.parametrize(
    ("key", "value"),
    [("actor_dims", "4, 4"), ("actor_dims", "1,2,3,4,5,6,7"), ("actor_dims", "big"), ("activation", "rm -rf")],
)
def test_bad_values_are_rejected(key, value):
    p = defaults()
    p[key] = value
    with pytest.raises(StudioError):
        t.check_train_opts(p)


def test_out_of_range_number_is_rejected():
    o = next(o for o in t.TRAIN_OPTS if o["kind"] in ("float", "int"))
    with pytest.raises(StudioError):
        t.check_opt(o, o["max"] * 10 + 1)
    with pytest.raises(StudioError):
        t.check_opt(o, "not a number")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, "true"), (False, "false"), (3, "3"), (0.5, "0.5"), ([512, 256], "[512,256]"), ("elu", "elu")],
)
def test_hydra_value(value, expected):
    assert t.hydra_value(value) == expected


@pytest.mark.parametrize("value", ["a=b", "x y", "Elu", "$(id)", "1e3"])
def test_hydra_value_rejects_free_text(value):
    with pytest.raises(StudioError):
        t.hydra_value(value)


def test_early_stop_rule_starts_at_the_resume_iteration():
    p = defaults()
    p["stop_early"] = True
    _, env = t.train_args(p, start=4000, warm=True)
    rule = json.loads(env["STUDIO_EARLY_STOP"])
    assert rule["start_it"] == 4000


def test_default_config_matches_the_recorded_tracker_defaults():
    """The studio's stated defaults equal those a real no-override run dumped (tests/fixtures/train_defaults.json).

    Refresh the fixture after a tracker or Isaac Lab upgrade with scripts/check_train_defaults.py --write-fixture.
    """
    import math

    fixture = json.loads((ROOT / "tests/fixtures/train_defaults.json").read_text())["values"]
    expected = t.default_config()
    assert set(expected) == set(fixture)
    for path, v in expected.items():
        got = fixture[path]
        if isinstance(v, float) or isinstance(got, float):
            assert math.isclose(float(v), float(got), rel_tol=1e-9, abs_tol=1e-12), path
        else:
            assert v == got, path
