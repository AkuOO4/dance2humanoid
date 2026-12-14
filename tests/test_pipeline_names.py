"""Project and run names reach file paths and systemd unit names, so the studio restricts them."""

from __future__ import annotations

import pytest

pipeline = pytest.importorskip("pipeline")
from errors import StudioError  # noqa: E402


@pytest.mark.parametrize("name", ["Thattadavu1", "dance_B0", "a", "clip-2", "x" * 40])
def test_good_names(name):
    assert pipeline.check_name(name) == name


@pytest.mark.parametrize(
    "name", ["", "1clip", "../etc", "a/b", "a b", "x" * 41, "naïve", "a;rm", None, 5, "-rf"],
)
def test_bad_names(name):
    with pytest.raises(StudioError):
        pipeline.check_name(name)
