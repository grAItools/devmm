#!/usr/bin/env sh
# block-destructive.sh — canonical destructive-command matcher.
#
# Reads candidate command text on stdin; exits 2 if it matches a forbidden
# pattern, 0 otherwise. This is the single source of truth for the deny-list.
#
# Consumers:
#   - Claude Code: the PreToolUse(Bash) hook in .claude/settings.json pipes the
#     tool input here.
#   - OpenCode: cannot call a script, so the deny globs in
#     .opencode/opencode.jsonc restate these patterns by hand — keep in sync.
#
# See .agents/README.md for the single-source-of-truth rationale.
# The matched pattern goes to stderr: a bare `exit 2` reaches the agent as an
# unexplained refusal, which it answers by rewording and retrying the same
# command. Naming the pattern makes the refusal actionable in one turn.
match=$(grep -oE 'rm -rf|push --force|reset --hard|DROP TABLE' | head -n 1)
if [ -n "$match" ]; then
	echo "block-destructive: refused — matches the deny-list pattern '$match'." >&2
	exit 2
fi
exit 0
