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

`xfail(strict=True)` marks shapes the current template allows and an earlier
one denied. Strict is the point: when upstream fixes one, the XPASS fails the
gate and says to promote the case back to a plain assertion.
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

# Upstream issue tracking the fail-open shapes marked xfail below.
UPSTREAM = "grAItools/harness-copier-template#40"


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
    ],
)
def test_allows_read_only_commands(command: str) -> None:
    assert verdict(command) == ALLOW


@pytest.mark.xfail(strict=True, reason=f"fail-open in the template guard; {UPSTREAM}")
@pytest.mark.parametrize(
    "command",
    [
        # Rule 2's `[^'\"]*` halts at a quote nested inside the runner's script.
        "bash -c 'git fetch && echo \"resetting\" && git reset --hard origin/main'",
        # The `-…c` flag must be adjacent to the shell name.
        "bash -euo pipefail -c 'rm -rf /tmp/x'",
        "bash --norc -c 'rm -rf /tmp/x'",
        # A continuation line starts inside the quoted string, so its closing
        # quote is unmatched and nothing after it is reachable.
        'git commit -m "fix: thing\n\nLonger body." && rm -rf build',
        # $'…' permits \' inside, desynchronising the quote-parity model.
        "git commit -m $'fix don\\'t break' && rm -rf build",
        # `piped` cannot cross a second pipe, and allows only a `sudo` prefix.
        "echo 'rm -rf /data' | tee /tmp/x | sh",
        "echo 'rm -rf /data' | env sh",
        # Write-then-run: denied by the earlier plain-substring form.
        "printf 'rm -rf /tmp/x' > s.sh; sh s.sh",
    ],
)
def test_known_fail_open_shapes(command: str) -> None:
    """Shapes an earlier template denied that the current one allows."""
    assert verdict(command) == DENY


@pytest.mark.xfail(
    strict=True, reason=f"--force-with-lease is prefix-matched by --force; {UPSTREAM}"
)
def test_allows_force_with_lease() -> None:
    """`--force-with-lease` is the safe, lease-checked push; it has no rewrite."""
    assert verdict("git push --force-with-lease origin main") == ALLOW
