"""Structure checks for the inventory RL notebook (standard library only)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "Inventory_RL.ipynb"


def test_notebook_is_valid_nbformat():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert len(nb.get("cells", [])) >= 20


def test_notebook_has_code_and_markdown():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    kinds = {c.get("cell_type") for c in nb["cells"]}
    assert "code" in kinds and "markdown" in kinds


def test_no_embedded_credentials():
    pattern = re.compile(r"(api[_-]?key|password|secret|token)\s*=\s*['\"][^'\"]{8,}['\"]", re.I)
    assert not pattern.search(NB_PATH.read_text(encoding="utf-8"))
