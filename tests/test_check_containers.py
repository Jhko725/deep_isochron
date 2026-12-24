"""Positional contracts for named tuples."""

from pathlib import Path

import check_containers


def test_tuple_contract(tmp_path: Path) -> None:
    """The declaration and its order matter independently of the class name."""
    path = tmp_path / "bundle.py"
    for name, doc, valid in [
        ("Pair", "Tuple contract — Loader unpacks (x, y) in this order.", True),
        ("BadParams", "", False),
        ("Reverse", "Tuple contract — Loader unpacks (y, x) in this order.", False),
    ]:
        path.write_text(
            f'class {name}(NamedTuple):\n    """{doc}"""\n    x:int\n    y:int\n'
        )
        assert bool(list(check_containers.problems(path))) != valid
