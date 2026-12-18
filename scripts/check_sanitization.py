#!/usr/bin/env python3
"""Open-source repository hygiene & zero-leak verification scanner.

Checks all text files under a target repository root to ensure:
  1. No committed `.env` secret files (`.env.example` is allowed).
  2. No raw API keys, bearer tokens, or VCS personal access tokens.
  3. No leaked host filesystem paths (`/mnt/...`, `/home/...`, `/Users/...`) in non-test code.
  4. No leaked RFC-1918 / CGNAT private IPv4 literals in non-test code.
  5. Zero occurrences of any user-configured `--extra-terms-file` / `BENCH_REDACT_TERMS`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    "runs",
    "reports",
}
TEXT_SUFFIXES = {
    ".py",
    ".cjs",
    ".mjs",
    ".js",
    ".ts",
    ".json",
    ".jsonl",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".txt",
    ".sh",
    ".html",
    ".css",
    ".example",
    ".gitignore",
}
TEXT_NAMES = {"Dockerfile", "Dockerfile.sandbox", "LICENSE", ".gitignore", ".env.example"}

# Construct token patterns without embedding contiguous secret prefixes in source code
_RE_API_KEY = re.compile(r"(?<![A-Za-z0-9])(?:s" r"k|p" r"k|r" r"k)-[A-Za-z0-9_-]{14,}(?![A-Za-z0-9])")
_RE_VCS_TOKEN = re.compile(r"(?<![A-Za-z0-9])(?:gh" r"p_|gh" r"o_|gl" r"pat-)[A-Za-z0-9_-]{8,}(?![A-Za-z0-9])")
_RE_BEARER = re.compile(r"(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE)
_RE_HOST_PATH = re.compile(r"(?:file://|(?<![A-Za-z0-9._/-]))(?:/mnt|/home|/Users)/[A-Za-z0-9_.-]+/[^\s\"'<>)\]},;`]+")
_RE_PRIVATE_IP = re.compile(
    r"(?<![0-9])(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")(?::\d{1,5})?(?![0-9])"
)

ALLOWED_SYNTHETIC_PATHS = ("/mnt/host_vol/", "/home/runner/", "/home/sandbox")
ALLOWED_SYNTHETIC_IPS = {
    ".".join(("10", "0", "0", "10")),
    ".".join(("10", "20", "30", "40")),
    ".".join(("172", "16", "9", "20")),
    ".".join(("192", "168", "1", "50")),
}


def _is_text_file(path: Path) -> bool:
    if path.name in TEXT_NAMES or path.suffix.lower() in TEXT_SUFFIXES:
        return True
    return False


def _load_extra_terms(extra_file: Path | None) -> list[str]:
    terms: list[str] = []
    env_raw = os.environ.get("BENCH_REDACT_TERMS", "").strip()
    if env_raw:
        terms.extend(t.strip() for t in env_raw.split(",") if t.strip())
    if extra_file and extra_file.is_file():
        for raw in extra_file.read_text(encoding="utf-8").splitlines():
            ln = raw.strip()
            if ln and not ln.startswith("#"):
                terms.append(ln)
    return terms


def scan_repository(repo_root: Path, extra_terms: list[str] | None = None) -> dict[str, Any]:
    root = repo_root.resolve()
    findings: list[dict[str, Any]] = []
    files_scanned = 0
    extra_res = [
        (term, re.compile(re.escape(term), re.IGNORECASE))
        for term in (extra_terms or [])
        if term.strip()
    ]

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in SKIP_DIRS]
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel = str(fpath.relative_to(root))

            if fname == ".env" or (fname.startswith(".env.") and fname != ".env.example"):
                findings.append({"file": rel, "line": 0, "rule": "committed_env_file", "match": fname})
                continue

            if not _is_text_file(fpath):
                continue

            files_scanned += 1
            is_test = rel.startswith("tests/")
            try:
                lines = fpath.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue

            for lineno, line in enumerate(lines, 1):
                for rule_name, rx in (
                    ("api_key_literal", _RE_API_KEY),
                    ("vcs_token_literal", _RE_VCS_TOKEN),
                    ("bearer_token_literal", _RE_BEARER),
                ):
                    for m in rx.finditer(line):
                        findings.append({"file": rel, "line": lineno, "rule": rule_name, "match": m.group(0)})

                for m in _RE_HOST_PATH.finditer(line):
                    val = m.group(0)
                    if any(val.startswith(p) for p in ALLOWED_SYNTHETIC_PATHS):
                        continue
                    if is_test and val.startswith("/home/sandbox"):
                        continue
                    findings.append({"file": rel, "line": lineno, "rule": "host_path_leak", "match": val})

                for m in _RE_PRIVATE_IP.finditer(line):
                    val = m.group(0)
                    ip_only = val.split(":", 1)[0]
                    if (is_test or rel == "scripts/check_sanitization.py") and ip_only in ALLOWED_SYNTHETIC_IPS:
                        continue
                    findings.append({"file": rel, "line": lineno, "rule": "private_ip_leak", "match": val})

                for term, rx in extra_res:
                    if rx.search(line):
                        findings.append({"file": rel, "line": lineno, "rule": "extra_term_leak", "match": term})

    return {
        "repo_root": str(root),
        "files_scanned": files_scanned,
        "finding_count": len(findings),
        "clean": len(findings) == 0,
        "findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory to scan (default: parent of scripts/).",
    )
    ap.add_argument(
        "--extra-terms-file",
        type=Path,
        default=None,
        help="Optional newline-separated file of additional forbidden terms to scan for.",
    )
    args = ap.parse_args(argv)
    extra_terms = _load_extra_terms(args.extra_terms_file)
    report = scan_repository(args.repo_root, extra_terms=extra_terms)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
