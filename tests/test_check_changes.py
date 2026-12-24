"""Tests of ``scripts/checks/check_changes.py``: which commits count as reviews."""

import subprocess
from pathlib import Path

import check_changes
import pytest


DOCUMENT = Path("docs/changes/2026-01-01-example.md")
JOON = ("Joon", "joon@example.org")
CLAUDE = ("Claude", check_changes.CLAUDE_EMAIL)


def _document(*rows: str) -> str:
    """A change document whose *Review notes* hold one round with `rows`."""
    head = "## Review notes\n\n### Round 1: from `0000000`\n\n"
    table = "| Change | Thoughts | Modifications |\n|---|---|---|\n"
    return head + table + "".join(f"{row}\n" for row in rows)


def _commit(text: str, author: tuple[str, str], message: str) -> str:
    """Commit `text` as the document under `author`, and return the commit's hash."""
    DOCUMENT.parent.mkdir(parents=True, exist_ok=True)
    DOCUMENT.write_text(text, encoding="utf-8")
    name, email = author
    identity = ["-c", f"user.name={name}", "-c", f"user.email={email}"]
    subprocess.run(["git", "add", "."], check=True)
    subprocess.run(
        ["git", *identity, "commit", "--quiet", "--no-verify", "-m", message],
        check=True,
    )
    shown = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    )
    return shown.stdout.strip()


@pytest.mark.parametrize("agent", [CLAUDE, ("Codex", "codex@openai.com")])
def test_review_commits_are_those_agents_did_not_write(
    agent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit that adds rows is a review only when neither its author nor a
    ``Co-Authored-By`` trailer names an agent. A human review counts."""
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "--quiet"], check=True)
    one = "| `a.py` — new. | | |"
    two = "| `b.py` — new. | | |"
    three = "| `c.py` — new. | | |"
    base = _commit(_document(), JOON, "Base")
    _commit(_document(one), agent, "Rows by agent as author")
    _commit(
        _document(one, two),
        JOON,
        f"Rows by agent under a trailer\n\nCo-Authored-By: {agent[0]} <{agent[1]}>",
    )
    rows_by_joon = _commit(_document(one, two, three), JOON, "Rows by Joon")
    reviewed = "| `a.py` — new. | Fine. | |"
    review = _commit(_document(reviewed, two, three), JOON, "Review")
    _commit(_document(reviewed, two, three) + "\nA note.\n", JOON, "Text elsewhere")

    assert check_changes.review_commits(base, DOCUMENT) == [rows_by_joon, review]


def test_bundle_replay_only_adds_blank_reviewer_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replay keeps its human publisher but only new blank pairs are exempt."""
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "--quiet"], check=True)
    one = "| `a.py` — new. | Fine. | |"
    two = "| `b.py` — new. | | |"
    three = "| `c.py` — new. | | |"
    base = _commit(_document(one), JOON, "Base")
    replay = f"Replay implementation\n\nBundle-commit: {base}"
    _commit(_document(one, two), JOON, replay)
    revised = "| `a.py` — new. | Fine. | Done. |"
    edit = _commit(_document(revised, two, three), JOON, replay)
    cleared = _commit(_document(one, two, three), JOON, replay)
    removal = _commit(_document(one, two), JOON, replay)
    malformed = _commit(
        _document(one, two, three), JOON, "Rows\n\nBundle-commit: unknown"
    )
    assert check_changes.review_commits(base, DOCUMENT) == [
        edit,
        cleared,
        removal,
        malformed,
    ]
