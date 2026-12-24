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
    """Ignore agent-authored and co-authored feedback, but count a human edit."""
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "--quiet"], check=True)
    blank = "| `a.py` — new. | | |"
    fixed = "| `a.py` — new. | | Fixed. |"
    base = _commit(_document(blank), JOON, "Base")
    _commit(_document(fixed), agent, "Agent records a fix")
    _commit(
        _document(blank),
        JOON,
        f"Agent clears the note\n\nCo-Authored-By: {agent[0]} <{agent[1]}>",
    )
    reviewed = _document("| `a.py` — new. | Fine. | |")
    review = _commit(reviewed, JOON, "Review")
    _commit(reviewed + "\nA note.\n", JOON, "Text elsewhere")
    assert check_changes.review_commits(base, DOCUMENT) == [review]


def test_only_feedback_changes_count_as_reviews(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blank rows, descriptions and row order leave existing feedback intact."""
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "--quiet"], check=True)
    one = "| `a.py` — new. | Fine. | |"
    two = "| `b.py` — new. | | |"
    three = "| `c.py` — new. | | Done. |"
    base = _commit(_document(one, three), JOON, "Base")
    _commit(_document(one, two, three), JOON, "Add a blank row")
    renamed = one.replace("new.", "revised.")
    _commit(_document(three, two, renamed), JOON, "Reorder and describe")
    _commit(_document(three, renamed), JOON, "Remove the blank row")
    revised = renamed.replace("Fine.", "Please check.")
    edit = _commit(_document(three, revised, two), JOON, "Edit and add a blank row")
    modified = "| `b.py` — new. | | Done. |"
    duplicate = _commit(_document(three, revised, modified), JOON, "Same fix twice")
    clear = _commit(_document(three, revised, two), JOON, "Clear one fix")
    removal = _commit(_document(revised, two), JOON, "Delete a filled row")
    assert check_changes.review_commits(base, DOCUMENT) == [
        edit,
        duplicate,
        clear,
        removal,
    ]


def test_staged_review_ignores_empty_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index and committed history use the same rule for blank rows."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", JOON[1])
    monkeypatch.setenv("GIT_AUTHOR_NAME", JOON[0])
    subprocess.run(["git", "init", "--quiet"], check=True)
    _commit(_document(), JOON, "Base")
    for feedback in ("", "Please check."):
        DOCUMENT.write_text(
            _document(f"| `a.py` — new. | {feedback} | |"), encoding="utf-8"
        )
        subprocess.run(["git", "add", str(DOCUMENT)], check=True)
        assert check_changes.staged_review(DOCUMENT) == bool(feedback)
