#!/usr/bin/env python3
"""Validate the public MLCompete notebooks without third-party dependencies."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_ROOT = ROOT / "notebooks"
WORKSPACE_NOTEBOOK = NOTEBOOK_ROOT / "mlcompete" / "problem-workspace.ipynb"
WORKSPACE_PLACEHOLDER = "__MLCOMPETE_WORKSPACE_CODE__"
API_BASE_URL_PLACEHOLDER = "__MLCOMPETE_API_BASE_URL__"
WORKSPACE_BOOTSTRAP_TAG = "mlcompete-bootstrap"
# MLCompete replaces these cells in the personalized notebook when the problem has a
# baseline: the solution cell receives the baseline, the submit cell submits on Run all.
WORKSPACE_SOLUTION_TAG = "mlcompete-solution"
WORKSPACE_SUBMIT_TAG = "mlcompete-submit"
SOLUTION_CELL_PREFIX = "%%writefile {WORKSPACE}/solution.py\n"

REQUIRED_WORKSPACE_SNIPPETS = (
    "/colab/sessions/exchange",
    "/colab/sessions/submissions",
    "X-MLCompete-Colab-Token",
)

FORBIDDEN_SNIPPETS = (
    "drive.mount(",
    "from google.colab import drive",
    "google.colab.drive",
)

SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bgh[opsu]_[0-9A-Za-z]{30,}\b"),
)


class ValidationError(Exception):
    """A human-readable notebook validation failure."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def load_notebook(path: Path) -> tuple[dict[str, Any], str]:
    try:
        raw = path.read_text(encoding="utf-8")
        notebook = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValidationError(f"cannot read valid UTF-8 notebook JSON: {error}") from error

    require(isinstance(notebook, dict), "top-level notebook value must be an object")
    return notebook, raw


def source_text(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    if isinstance(source, str):
        return source
    require(isinstance(source, list), "cell source must be a string or list of strings")
    require(all(isinstance(line, str) for line in source), "cell source contains a non-string value")
    return "".join(source)


def compile_code_cell(source: str, path: Path, index: int) -> None:
    python_source = source
    if source.startswith("%%writefile"):
        _, separator, python_source = source.partition("\n")
        require(bool(separator), f"cell {index}: %%writefile has no file body")
    elif source.lstrip().startswith("%%"):
        raise ValidationError(f"cell {index}: unsupported cell magic")

    try:
        compile(python_source, f"{path}:cell-{index}", "exec")
    except SyntaxError as error:
        raise ValidationError(
            f"cell {index}: invalid Python syntax at line {error.lineno}: {error.msg}"
        ) from error


def validate_common(path: Path, notebook: dict[str, Any], raw: str) -> None:
    require(notebook.get("nbformat") == 4, "nbformat must be 4")
    require(isinstance(notebook.get("nbformat_minor"), int), "nbformat_minor must be an integer")

    cells = notebook.get("cells")
    require(isinstance(cells, list) and cells, "notebook must contain cells")

    for index, cell in enumerate(cells):
        require(isinstance(cell, dict), f"cell {index}: must be an object")
        cell_type = cell.get("cell_type")
        require(cell_type in {"code", "markdown", "raw"}, f"cell {index}: unsupported cell type")
        metadata = cell.get("metadata", {})
        require(isinstance(metadata, dict), f"cell {index}: metadata must be an object")
        tags = metadata.get("tags", [])
        require(isinstance(tags, list), f"cell {index}: metadata.tags must be an array")
        require(all(isinstance(tag, str) for tag in tags), f"cell {index}: tags must be strings")
        text = source_text(cell)

        if cell_type == "code":
            require(cell.get("execution_count") is None, f"cell {index}: execution_count must be null")
            require(cell.get("outputs") == [], f"cell {index}: outputs must be empty")
            compile_code_cell(text, path, index)
        else:
            require("outputs" not in cell, f"cell {index}: non-code cell must not contain outputs")
            require(
                "execution_count" not in cell,
                f"cell {index}: non-code cell must not contain execution_count",
            )

    lowered = raw.lower()
    for snippet in FORBIDDEN_SNIPPETS:
        require(snippet not in lowered, f"forbidden integration found: {snippet}")
    for pattern in SECRET_PATTERNS:
        require(pattern.search(raw) is None, f"possible committed secret matches {pattern.pattern!r}")


def validate_workspace(notebook: dict[str, Any], raw: str) -> None:
    metadata = notebook.get("metadata")
    require(isinstance(metadata, dict), "metadata must be an object")
    mlcompete = metadata.get("mlcompete")
    require(isinstance(mlcompete, dict), "metadata.mlcompete must be an object")
    require(mlcompete.get("schemaVersion") == 2, "metadata.mlcompete.schemaVersion must equal 2")

    require(
        raw.count(WORKSPACE_PLACEHOLDER) == 1,
        f"notebook must contain exactly one literal {WORKSPACE_PLACEHOLDER}",
    )
    require(
        raw.count(API_BASE_URL_PLACEHOLDER) == 1,
        f"notebook must contain exactly one literal {API_BASE_URL_PLACEHOLDER}",
    )
    cells = notebook["cells"]
    tagged_cells = [
        cell
        for cell in cells
        if WORKSPACE_BOOTSTRAP_TAG in cell.get("metadata", {}).get("tags", [])
    ]
    require(
        len(tagged_cells) == 1,
        f"notebook must contain exactly one cell tagged {WORKSPACE_BOOTSTRAP_TAG!r}",
    )
    require(tagged_cells[0].get("cell_type") == "code", "bootstrap-tagged cell must be code")
    source = "\n".join(source_text(cell) for cell in cells)
    first_code = next((source_text(cell) for cell in cells if cell.get("cell_type") == "code"), None)
    require(first_code is not None, "notebook must contain a code cell")
    require(WORKSPACE_PLACEHOLDER in first_code, "workspace placeholder must be in the first code cell")
    require(API_BASE_URL_PLACEHOLDER in first_code, "API placeholder must be in the first code cell")
    require(
        tagged_cells[0] is next(cell for cell in cells if cell.get("cell_type") == "code"),
        "bootstrap tag must be on the first code cell",
    )
    require("getpass.getpass" in first_code, "first code cell must provide a non-echoing prompt fallback")

    for snippet in REQUIRED_WORKSPACE_SNIPPETS:
        require(snippet in source, f"required workspace integration is missing: {snippet}")

    def single_tagged_code_cell(tag: str) -> int:
        indexes = [
            index
            for index, cell in enumerate(cells)
            if tag in cell.get("metadata", {}).get("tags", [])
        ]
        require(len(indexes) == 1, f"notebook must contain exactly one cell tagged {tag!r}")
        require(cells[indexes[0]].get("cell_type") == "code", f"{tag!r} cell must be code")
        return indexes[0]

    bootstrap_index = cells.index(tagged_cells[0])
    solution_index = single_tagged_code_cell(WORKSPACE_SOLUTION_TAG)
    submit_index = single_tagged_code_cell(WORKSPACE_SUBMIT_TAG)
    require(
        bootstrap_index < solution_index < submit_index,
        "the solution cell must follow the bootstrap cell and precede the submit cell",
    )
    require(
        source_text(cells[solution_index]).startswith(SOLUTION_CELL_PREFIX),
        "the solution cell must write {WORKSPACE}/solution.py",
    )

    require(
        '_MLCOMPETE_RUNTIME_TOKEN = _exchange.pop("token")' in source,
        "runtime token must be removed from the exchange payload",
    )
    require("os.environ[" not in source, "notebook must not persist credentials in environment variables")


def validate_academy(path: Path, notebook: dict[str, Any], raw: str) -> None:
    # Academy labs are standalone teaching material. MLCompete login and
    # submission capabilities belong exclusively to the problem workspace.
    match = re.fullmatch(r"([a-z0-9]+(?:-[a-z0-9]+)*)-(ro|en)\.ipynb", path.name)
    if not match:
        raise ValidationError("expected an Academy slug and language in the filename")
    slug, locale = match.groups()
    metadata = notebook.get("metadata")
    require(isinstance(metadata, dict), "metadata must be an object")
    require(metadata.get("academia") == {"schemaVersion": 1, "slug": slug, "locale": locale},
            "metadata.academia must match the filename")
    for token in (*REQUIRED_WORKSPACE_SNIPPETS, WORKSPACE_PLACEHOLDER, API_BASE_URL_PLACEHOLDER):
        require(token not in raw, "Academy notebooks cannot contain workspace credentials or sessions")

    sibling = path.with_name(f"{slug}-{'ro' if locale == 'en' else 'en'}.ipynb")
    other, _ = load_notebook(sibling)
    def code_cells(doc: dict[str, Any]) -> list[str]:
        return [source_text(cell) for cell in doc.get("cells", []) if isinstance(cell, dict) and cell.get("cell_type") == "code"]

    code = code_cells(notebook)
    require(len(code) >= 2 and code == code_cells(other), "RO and EN must run the same code")


def validate(path: Path) -> None:
    notebook, raw = load_notebook(path)
    validate_common(path, notebook, raw)
    if path == WORKSPACE_NOTEBOOK:
        validate_workspace(notebook, raw)
    elif path.parent == NOTEBOOK_ROOT / "academia":
        validate_academy(path, notebook, raw)


def main() -> int:
    notebooks = sorted(NOTEBOOK_ROOT.rglob("*.ipynb"))
    if not notebooks:
        print("No notebooks found.", file=sys.stderr)
        return 1

    failures: list[str] = []
    for path in notebooks:
        relative = path.relative_to(ROOT)
        try:
            validate(path)
        except ValidationError as error:
            failures.append(f"{relative}: {error}")
            print(f"FAIL {relative}: {error}", file=sys.stderr)
        else:
            print(f"OK   {relative}")

    if WORKSPACE_NOTEBOOK not in notebooks:
        failures.append(f"missing canonical notebook: {WORKSPACE_NOTEBOOK.relative_to(ROOT)}")

    if failures:
        print(f"\n{len(failures)} notebook validation failure(s).", file=sys.stderr)
        return 1

    print(f"\nValidated {len(notebooks)} notebook(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
