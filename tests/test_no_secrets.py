"""Automated secret-leak and machine-path audit across the entire repository."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Patterns that must never appear in any file inside the repository.
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Google API key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("Google OAuth access token", re.compile(r"ya29\.[0-9A-Za-z\-_]{20,}")),
    ("Google OAuth client secret", re.compile(r"GOCSPX-[0-9A-Za-z\-_]{12,}")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("GitHub personal/OAuth token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("OpenAI/Anthropic style secret key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9\-_]{24,}\b")),
    ("Email address", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("Personal Windows user path", re.compile(r"(?i)[A-Z]:\\Users\\[A-Za-z0-9._\-]+")),
    ("Personal drive project path", re.compile(r"(?i)\b[DE]:\\(?:Unreal Projects|Truck Stop|Reactor Physics)")),
]

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "build", "dist", "colab_blender.egg-info"}


def test_repository_has_no_secrets_or_personal_paths():
    findings: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        # Skip this audit script's own regex literal definitions.
        if rel == "tests/test_no_secrets.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in FORBIDDEN_PATTERNS:
            for match in pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                findings.append(f"{rel}:{line_no}: matched {label} ({match.group(0)[:24]}...)")
    assert findings == [], "Forbidden secrets or personal paths found:\n" + "\n".join(findings)
