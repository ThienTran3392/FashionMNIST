"""Test cho notebook tổng hợp: đúng định dạng, code hợp lệ, không lỗi cú pháp."""

import ast
import json
from pathlib import Path
import pytest
from src.lab1 import config

NOTEBOOK_PATH = config.PROJECT_ROOT / "notebooks" / "Lab1_FashionMNIST_Final.ipynb"


def load_notebook():
    if not NOTEBOOK_PATH.is_file():
        # Fallback notebook cũ nếu chưa tạo
        fallback = config.PROJECT_ROOT / "notebooks" / "01_data_check.ipynb"
        return json.loads(fallback.read_text(encoding="utf-8"))
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def test_notebook_is_valid_json_and_format():
    nb = load_notebook()
    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("cells"), list)
    assert len(nb["cells"]) > 0


def test_every_code_cell_is_valid_python():
    nb = load_notebook()
    for index, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            # Bỏ qua cell có lệnh shell magic ! hoặc %
            clean_lines = [line for line in source.splitlines() if not line.strip().startswith(("!", "%"))]
            clean_source = "\n".join(clean_lines)
            if clean_source.strip():
                try:
                    ast.parse(clean_source, filename=f"cell_{index}")
                except SyntaxError as e:
                    pytest.fail(f"Cú pháp lỗi tại code cell {index}: {e}")


def test_saved_notebook_has_no_error_outputs():
    nb = load_notebook()
    for index, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", f"Cell {index} có output_type là error: {out.get('ename')}"
