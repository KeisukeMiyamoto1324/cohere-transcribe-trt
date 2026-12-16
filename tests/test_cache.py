from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cohere.backend.engine import cached_plan


def test_cache_separates_checkpoints_and_devices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COHERE_TRT_CACHE", str(tmp_path))
    with (
        patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(name="GPU A", uuid="a")) as device,
        patch(
            "cohere.backend.engine.build",
            side_effect=[
                b"encoder",
                b"decoder",
                b"revision",
                b"large-profile",
                b"device",
            ],
        ) as build,
    ):
        path = Path("revision-1")
        plan = cached_plan(path, "encoder")
        assert cached_plan(path, "encoder") == plan
        assert build.call_count == 1
        assert cached_plan(path, "decoder").read_bytes() == b"decoder"
        assert cached_plan(Path("revision-2"), "encoder").read_bytes() == b"revision"
        assert cached_plan(path, "encoder", 128).read_bytes() == b"large-profile"
        assert cached_plan(path, "encoder") == plan
        device.return_value = SimpleNamespace(name="GPU A", uuid="b")
        assert cached_plan(path, "encoder").read_bytes() == b"device"
        assert plan.read_bytes() == b"encoder"


def test_failed_build_does_not_publish_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COHERE_TRT_CACHE", str(tmp_path))
    with (
        patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(name="GPU A", uuid="a")),
        patch("cohere.backend.engine.build", side_effect=RuntimeError("build failure")),
        pytest.raises(RuntimeError, match="build failure"),
    ):
        cached_plan(Path("revision"), "encoder")
    assert not list(tmp_path.rglob("*.plan"))
