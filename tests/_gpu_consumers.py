"""Consumer-library imports for the GPU hardware suites."""

from __future__ import annotations

import importlib
from typing import Any

import pytest


def require_module(name: str) -> Any:
    """Import `name`, failing the test when it cannot be imported.

    GPU tests only execute after an explicit `DEVMM_GPU` opt-in, where a skip
    on a missing library would let a partial install report green.
    """
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        pytest.fail(
            f"the GPU suites require {name!r}, which cannot be imported ({exc}); "
            "see development/testing.md for the install recipe",
            pytrace=False,
        )
