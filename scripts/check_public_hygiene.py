#!/usr/bin/env python3
"""Tier-1 public-repository structural hygiene scanner (zero private literals).

Rejects accidentally committed Tailscale hostnames, RFC 6598 CGNAT IPs (outside
the 100.64.0.0/10 spec CIDR and 100.64.0.0/24 synthetic test/doc range),
absolute local home directory paths (outside generic placeholder usernames),
PEM private key blocks, and common secret token prefixes. Host-specific private
deny-patterns stay strictly in local Tier-2 pre-push config.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2",
    ".ttf", ".otf", ".pdf", ".zip", ".tar", ".gz", ".zst", ".mp3", ".mp4", ".ogg",
})

SKIP_PATHS = frozenset({
    "scripts/check_public_hygiene.py",
})

# Generic placeholder usernames commonly used in public docs and unit-test fixtures.
GENERIC_PLACEHOLDER_USERS = frozenset({
    "alice",
    "bob",
    "demo",
    "dev",
    "example",
    "user",
})

STRUCTURAL_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "tailnet-hostname",
        re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.tail[a-z0-9-]+\.ts\.net\b", re.IGNORECASE),
    ),
    (
        "cgnat-ip",
        re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),
    ),
    (
        "local-home-path",
        re.compile(r"""(?:^|[\s"'`(=:])/(?:Users|home)/([A-Za-z0-9._-]+)/"""),
    ),
    (
        "pem-private-key",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    ),
    (
        "secret-token-prefix",
        re.compile(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b"
            r"|\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b"
            r"|\bAKI[AD][0-9A-Z]{16}\b"
        ),
    ),
]


def is_allowed_placeholder(rule_name: str, match: re.Match[str]) -> bool:
    if rule_name == "cgnat-ip":
        # Allow only the RFC 6598 CIDR literal (100.64.0.0/10) and synthetic
        # documentation/test fixtures in the narrow 100.64.0.0/24 subnet.
        return match.group(0).startswith("100.64.0.")
    if rule_name == "local-home-path":
        return match.group(1).lower() in GENERIC_PLACEHOLDER_USERS
    return False


def scan_text(rel_path: str, text: str) -> list[str]:
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_name, pattern in STRUCTURAL_RULES:
            for match in pattern.finditer(line):
                if is_allowed_placeholder(rule_name, match):
                    continue
                findings.append(f"{rel_path}:{lineno}: matched structural rule '{rule_name}'")
                break
    return findings


def tracked_files(repo_root: pathlib.Path) -> list[str]:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if res.returncode == 0:
        items = [p for p in res.stdout.decode("utf-8", errors="replace").split("\0") if p]
        if items:
            return items
    return [
        p.relative_to(repo_root).as_posix()
        for p in sorted(repo_root.rglob("*"))
        if p.is_file() and ".git" not in p.parts
    ]


def main(argv: list[str] | None = None) -> int:
    root = pathlib.Path(argv[0]).resolve() if argv else pathlib.Path.cwd().resolve()
    violations: list[str] = []
    for rel in tracked_files(root):
        if rel in SKIP_PATHS:
            continue
        path = root / rel
        if path.suffix.lower() in BINARY_EXTENSIONS or not path.is_file() or path.is_symlink():
            continue
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        violations.extend(scan_text(rel, raw.decode("utf-8", errors="replace")))

    if violations:
        for item in violations:
            print(item, file=sys.stderr)
        print(f"public-hygiene: {len(violations)} violation(s) found.", file=sys.stderr)
        return 1
    print("public-hygiene: clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
