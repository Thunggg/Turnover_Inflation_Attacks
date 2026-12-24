"""No author names, institution names, user names, absolute home paths or e-mail addresses
in the repository. Identifying words are checked by hash so this file does not contain them."""

import hashlib
import re
from pathlib import Path

SKIP_DIRS = {"_backup", "_paper_src", "outputs", ".git", "__pycache__", ".pytest_cache", ".mypy_cache",
             ".ruff_cache", "dist", "build"}
TEXT = {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".cfg", ".sh", ".csv", ".json", ".cff", ".tex", ""}
FORBIDDEN_WORD_HASHES = {"b4d7f34f7fe0f2c2", "47f50cd230d189cf", "560b14e5c4a4c8d5", "5d6ebc05d0f2e099"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
HOME = re.compile(r"(/home/|/Users/|[A-Za-z]:\\Users\\)[A-Za-z0-9_]")


def files(repo: Path):
    for p in repo.rglob("*"):
        rel = p.relative_to(repo)
        if p.is_file() and not (set(rel.parts) & SKIP_DIRS) and not any(x.endswith(".egg-info") for x in rel.parts):
            if p.suffix in TEXT and p.stat().st_size < 2_000_000:
                yield p


def test_no_identifying_strings(repo):
    hits = []
    for p in files(repo):
        text = p.read_text(errors="ignore")
        for m in EMAIL.finditer(text):
            if not m.group(0).endswith("@example.org"):
                hits.append(f"{p.relative_to(repo)}: e-mail")
        if HOME.search(text) and p.name != "test_anonymity.py" and p.name != "make_anonymous_archive.py":
            hits.append(f"{p.relative_to(repo)}: absolute home path")
        for w in set(re.findall(r"[A-Za-z0-9]+", text.lower())):
            if hashlib.sha256(w.encode()).hexdigest()[:16] in FORBIDDEN_WORD_HASHES:
                hits.append(f"{p.relative_to(repo)}: identifying word")
    assert not hits, hits
