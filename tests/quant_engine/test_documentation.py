"""Checks of the documents and of the text of the notebooks: relative links, justified prose, tables and formulas."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WRAPPER = '<div align="justify">'


def _texts():
    """(path, Markdown without code blocks) of every document and of every Markdown cell of the notebooks."""
    documents = [*ROOT.glob("*.md"), *(p for folder in ("docs", "notebooks", "scripts") for p in (ROOT / folder).rglob("*.md"))]
    texts = [(path, path.read_text(encoding="utf-8")) for path in documents if path.name != "CLAUDE.md"]
    assert texts, f"no documents in {ROOT}"
    for path in (p for p in (ROOT / "notebooks").rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        texts += [(path, "".join(cell["source"])) for cell in cells if cell["cell_type"] == "markdown"]
    return [(path, re.sub(r"^(`{3,}|~{3,}).*?^\1\s*$", "", text, flags=re.M | re.S)) for path, text in texts]


def _anchors(path):
    """Anchors that GitHub gives to the headings of a document."""
    headings = re.findall(r"^#{1,6} (.+?)\s*$", path.read_text(encoding="utf-8"), flags=re.M)
    plain = (re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", h).replace("`", "").replace("*", "") for h in headings)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in plain}


def test_relative_links_lead_to_existing_files_and_headings():
    broken = []
    for path, text in _texts():
        text = re.sub(r"`[^`\n]*`(?!\])", "", text)   # code spans outside link labels
        targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|srcset|href)="([^"]+)"', text)
        for target in targets:
            if re.match(r"[a-z]+:", target):   # https:, mailto:
                continue
            file, _, anchor = target.partition("#")
            linked = (path.parent / file).resolve() if file else path
            if not linked.exists() or (anchor and linked.suffix == ".md" and anchor not in _anchors(linked)):
                broken.append(f"{path.relative_to(ROOT)}: {target}")
    assert not broken, broken


def test_prose_is_justified_and_tables_state_their_alignment():
    wrong = []
    for path, text in _texts():
        prose = [line for line in text.split("\n") if len(line) > 60 and not re.match(r"\s*([#|<$]|\[!\[|!\[)", line)]
        if path.suffix == ".md" and prose and not re.search(rf"^{WRAPPER}\n\n.+\n\n</div>\s*$", text, flags=re.M | re.S):
            wrong.append(f"{path.relative_to(ROOT)}: {prose[0][:60]}")
        for row in re.findall(r"^\|(?:[ :\-]+\|)+ *$", text, flags=re.M):
            if not all(cell.strip().startswith(":") or cell.strip().endswith(":") for cell in row.strip().strip("|").split("|")):
                wrong.append(f"{path.relative_to(ROOT)}: {row}")
    assert not wrong, wrong


def test_formulas_have_single_backslashes():
    # A doubled backslash before a letter breaks the command: \\sigma prints a line break and "sigma".
    doubled = {str(path.relative_to(ROOT)) for path, text in _texts() if re.search(r"\$[^$]*\\\\[A-Za-z][^$]*\$", text)}
    assert not doubled, doubled
