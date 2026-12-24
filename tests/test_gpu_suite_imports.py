"""Consumer-library resolution in the GPU suites: once `DEVMM_GPU` opts in, a
missing library fails the run instead of skipping it, so a partial install
cannot report green."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests._gpu_consumers import require_module

_GPU_SUITES = ("test_cuda_gpu.py", "test_integrations_gpu.py", "test_rocm_gpu.py")


def test_require_module_returns_the_imported_module() -> None:
    assert require_module("json") is json


def test_require_module_fails_when_the_module_is_missing() -> None:
    with pytest.raises(pytest.fail.Exception, match="devmm_no_such_module"):
        require_module("devmm_no_such_module")


def test_require_module_fails_when_the_module_is_installed_but_broken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "devmm_broken_module.py").write_text("raise ImportError('libfoo.so missing')\n")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(pytest.fail.Exception, match=r"libfoo\.so missing"):
        require_module("devmm_broken_module")


@pytest.mark.parametrize("suite", _GPU_SUITES)
def test_gpu_suites_never_skip_on_a_missing_library(suite: str) -> None:
    source = (Path(__file__).parent / suite).read_text(encoding="utf-8")
    assert "importorskip" not in source
