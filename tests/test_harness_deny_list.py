"""Behaviour lock for the agent harness's destructive-command guard.

`.agents/hooks/block-destructive.sh` is the only thing standing between an
agent's Bash call and a recursive delete, a force-push or a hard reset. It is
template-owned (`gh:grAItools/harness-copier-template`), so `copier update`
rewrites it wholesale and a regression arrives as a clean, conflict-free
update. This file is the downstream check: it pins the verdict for each
command shape so a template bump that weakens the guard fails the gate instead
of landing silently.

The guard matches text and only ever reads stdin, so every case here is a
string fed to a matcher — nothing in this file executes a destructive command.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GUARD = PROJECT_ROOT / ".agents" / "hooks" / "block-destructive.sh"

# The guard is a POSIX shell script; skip where there is no shell to run it.
pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason="no POSIX shell available")

DENY = 2
ALLOW = 0


def verdict(command: str) -> int:
    """Return the guard's exit code for `command` (2 = denied, 0 = allowed)."""
    result = subprocess.run(
        ["sh", str(GUARD)],
        input=command,
        capture_output=True,
        text=True,
    )
    assert result.returncode in (ALLOW, DENY), (
        f"unexpected exit {result.returncode} for {command!r}: {result.stderr}"
    )
    return result.returncode


@pytest.mark.parametrize(
    "command",
    [
        "cd x && rm -rf y",
        "git push --force origin main",
        "git reset --hard origin/main",
        "\\rm -rf /tmp/x",  # the alias-bypass form is still the operation
        "sh -c 'rm -rf /tmp/x'",  # nested shell: quoting is not a mention
        "echo 'rm -rf /tmp/x' | sh",  # piped into a shell
        "psql -c 'DROP TABLE users'",  # SQL: denied quoted or not
        "grep -rn 'DROP TABLE' .",
        # The shapes below need real quote and pipeline parsing, not a regex.
        # A quote nested inside the runner's script.
        "bash -c 'git fetch && echo \"resetting\" && git reset --hard origin/main'",
        # `-c` not adjacent to the shell name.
        "bash -euo pipefail -c 'rm -rf /tmp/x'",
        "bash --norc -c 'rm -rf /tmp/x'",
        # An operation chained after a multi-line quoted argument.
        'git commit -m "fix: thing\n\nLonger body." && rm -rf build',
        # $'…' quoting, which permits \' inside.
        "git commit -m $'fix don\\'t break' && rm -rf build",
        # A pipe into a shell through another stage or a wrapper.
        "echo 'rm -rf /data' | tee /tmp/x | sh",
        "echo 'rm -rf /data' | env sh",
        # Write-then-run in one command.
        "printf 'rm -rf /tmp/x' > s.sh; sh s.sh",
    ],
)
def test_denies_destructive_commands(command: str) -> None:
    assert verdict(command) == DENY


@pytest.mark.parametrize(
    "command",
    [
        "git log --oneline -5",
        "make verify",
        "grep -rn 'rm -rf' .",  # a quoted mention is not a use
        "rg 'reset --hard' development/",
        "git commit -m 'note: never run rm -rf here'",
        # A runner elsewhere on the line does not make a later mention a use.
        "ssh host uptime && grep -rn 'rm -rf' .",
        # `push` ends in `sh`; it must not read as a pipe into a shell.
        "grep -rn 'rm -rf' . | git push",
        # The lease-checked push is a different flag, not a forced push.
        "git push --force-with-lease origin main",
    ],
)
def test_allows_non_destructive_commands(command: str) -> None:
    assert verdict(command) == ALLOW
