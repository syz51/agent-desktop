#!/usr/bin/env python3
"""Unit tests for the Tier-1 generic structural public-hygiene scanner."""

from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_public_hygiene as hygiene  # noqa: E402


class TestPublicHygiene(unittest.TestCase):
    def test_catches_all_structural_leak_classes(self) -> None:
        # Build synthetic leak samples dynamically so this tracked test file stays clean.
        samples = [
            (
                "tailnet.txt",
                "host = " + ".".join(["box", "tail12345", "ts", "net"]),
                "tailnet-hostname",
            ),
            (
                "cgnat.txt",
                "ip = " + ".".join(["100", "64", "12", "34"]),
                "cgnat-ip",
            ),
            (
                "cgnat_upper.txt",
                "ip = " + ".".join(["100", "101", "202", "5"]),
                "cgnat-ip",
            ),
            (
                "mac_home.txt",
                "path = " + "/".join(["", "Users", "jdoe", "project"]),
                "local-home-path",
            ),
            (
                "linux_home.txt",
                "path = " + "/".join(["", "home", "jdoe", "project"]),
                "local-home-path",
            ),
            (
                "pem.txt",
                "-----" + "BEGIN RSA PRIVATE KEY" + "-----",
                "pem-private-key",
            ),
            (
                "gh_tok.txt",
                "token = " + "ghp_" + "1234567890abcdefghij123456",
                "secret-token-prefix",
            ),
            (
                "sk_tok.txt",
                "key = " + "sk-proj-" + "1234567890abcdefghij123456",
                "secret-token-prefix",
            ),
            (
                "aws_tok.txt",
                "aws = " + "AKIA" + "0123456789ABCDEF",
                "secret-token-prefix",
            ),
        ]
        for rel_path, content, expected_rule in samples:
            with self.subTest(rel_path=rel_path):
                findings = hygiene.scan_text(rel_path, content)
                self.assertEqual(len(findings), 1, findings)
                self.assertIn(expected_rule, findings[0])

    def test_allows_rfc6598_cidr_synthetic_subnet_and_generic_placeholder_users(self) -> None:
        safe_lines = "\n".join([
            "range = 100.64.0.0/10",
            "peer_a = 100.64.0.2",
            "peer_b = 100.64.0.10",
            "mac_example = /Users/alice/Documents/notes.pdf",
            "demo_example = /Users/demo/script.md",
            "dev_example = /Users/dev/Code/agent-desktop",
            "linux_example = /home/user/.config/agent-desktop/policy.toml",
        ])
        self.assertEqual(hygiene.scan_text("docs/example.md", safe_lines), [])

    def test_catches_real_leak_sharing_line_with_allowed_placeholder(self) -> None:
        mixed_ip = "placeholder=100.64.0.2 real=" + ".".join(["100", "99", "88", "77"])
        ip_findings = hygiene.scan_text("mixed.txt", mixed_ip)
        self.assertEqual(len(ip_findings), 1)
        self.assertIn("cgnat-ip", ip_findings[0])

        mixed_home = "ok=/Users/alice/a.md bad=" + "/".join(["", "Users", "realuser", "b.md"])
        home_findings = hygiene.scan_text("mixed.txt", mixed_home)
        self.assertEqual(len(home_findings), 1)
        self.assertIn("local-home-path", home_findings[0])

    def test_scanner_and_test_files_contain_zero_private_literals(self) -> None:
        for filename in ("check_public_hygiene.py", "test_check_public_hygiene.py"):
            text = (SCRIPTS_DIR / filename).read_text(encoding="utf-8")
            self.assertEqual(hygiene.scan_text(f"scripts/{filename}", text), [])

    def test_cli_main_directory_scan_and_binary_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "clean.txt").write_text("hello 100.64.0.1 /Users/alice/file\n", encoding="utf-8")
            # Binary file with NUL byte should be skipped.
            cgnat_bytes = b".".join([b"100", b"99", b"88", b"77"])
            (root / "blob.bin").write_bytes(b"\x00" + cgnat_bytes)

            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = hygiene.main([str(root)])
            self.assertEqual(rc, 0, err.getvalue())

            leak = "host = " + ".".join(["srv", "tail9999", "ts", "net"]) + "\n"
            (root / "leak.txt").write_text(leak, encoding="utf-8")
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = hygiene.main([str(root)])
            self.assertEqual(rc, 1)
            self.assertIn("tailnet-hostname", err.getvalue())

    def test_live_repository_is_clean(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = hygiene.main([str(REPO_ROOT)])
        self.assertEqual(rc, 0, err.getvalue())


if __name__ == "__main__":
    unittest.main()
