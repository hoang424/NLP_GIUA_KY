from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any


@dataclass
class CellSpec:
    """Đại diện cho một cặp Markdown + Code kèm kết quả chạy và hình ảnh."""
    markdown: str
    code: str
    stdout: str = ""
    images_b64: list[str] = field(default_factory=list)


@dataclass
class CartItem:
    """Đại diện cho một câu / nhiệm vụ trong Giỏ bài nộp."""
    id: str
    heading: str
    task_type: str
    cells: list[CellSpec]
    summary: str = ""
    imports: list[str] = field(default_factory=list)


_STDLIB_MODULES = {
    "os", "re", "json", "math", "sys", "collections", "itertools", "functools",
}


def _import_sort_key(stmt: str) -> tuple[int, str, str]:
    s = stmt.strip()
    is_from = s.startswith("from ")
    if is_from:
        mod = s.split()[1].split(".")[0]
    else:
        mod = s.split()[1].split(",")[0].split(".")[0]

    if mod in _STDLIB_MODULES:
        group = 0
    elif mod in ("numpy", "pandas", "matplotlib", "seaborn"):
        group = 1
    elif mod in ("pyvi", "wordcloud", "spacy"):
        group = 2
    else:
        group = 3
    return (group, mod, s)


def consolidate_imports(import_lists: list[list[str]]) -> list[str]:
    """Gộp, khử trùng lặp và gộp chung các dòng `from <mod> import ...` theo nhóm."""
    plain_imports: set[str] = set()
    from_imports: dict[str, set[str]] = {}

    for lst in import_lists:
        for raw in lst:
            stmt = raw.strip()
            if not stmt:
                continue
            if stmt.startswith("from ") and " import " in stmt:
                mod_part, names_part = stmt[5:].split(" import ", 1)
                mod_name = mod_part.strip()
                names = [n.strip() for n in names_part.split(",") if n.strip()]
                from_imports.setdefault(mod_name, set()).update(names)
            else:
                plain_imports.add(stmt)

    merged: list[str] = list(plain_imports)
    for mod_name, names in from_imports.items():
        merged.append(f"from {mod_name} import {', '.join(sorted(names))}")

    return sorted(merged, key=_import_sort_key)


def format_preview_code(imports: list[str], cells: list[CellSpec], q_num: int = 1) -> str:
    """Định dạng khung Xem code Python theo từng khối chức năng rõ ràng."""
    sep = "# " + "=" * 68
    blocks: list[str] = []

    clean_imports = consolidate_imports([imports])
    if clean_imports:
        blocks.append(f"{sep}\n# KHAI BÁO THƯ VIỆN\n{sep}\n" + "\n".join(clean_imports))

    for idx, cell in enumerate(cells, 1):
        sub_title = _clean_sub_heading(cell.markdown) or f"Phần {idx}"
        blocks.append(f"{sep}\n# MỤC {q_num}.{idx}: {sub_title}\n{sep}\n{cell.code.strip()}")

    return "\n\n\n".join(blocks) + "\n"


def _clean_item_heading(heading: str) -> str:
    s = heading.strip()
    s = re.sub(r"^#+\s*", "", s)
    s = re.sub(r"^Câu\s+\d+\s*[:.\-]\s*", "", s, flags=re.IGNORECASE)
    return s.strip() or "Bài làm"


def _clean_sub_heading(md: str) -> str:
    s = md.strip()
    s = re.sub(r"^#+\s*", "", s)
    s = re.sub(r"^\d+(?:\.\d+)*[.:]\s*", "", s)
    return s.strip()


def _to_source_lines(text: str) -> list[str]:
    if not text:
        return []
    lines = text.splitlines()
    if not lines:
        return []
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def _make_markdown_cell(text: str, cell_id: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": _to_source_lines(text),
    }


def _make_code_cell(
    code: str,
    cell_id: str,
    execution_count: int | None = None,
    stdout: str = "",
    images_b64: list[str] | None = None,
    include_outputs: bool = True,
) -> dict[str, Any]:
    outputs: list[dict[str, Any]] = []
    if include_outputs:
        if stdout:
            outputs.append(
                {
                    "name": "stdout",
                    "output_type": "stream",
                    "text": _to_source_lines(stdout),
                }
            )
        for img_b64 in images_b64 or []:
            outputs.append(
                {
                    "output_type": "display_data",
                    "metadata": {},
                    "data": {
                        "image/png": img_b64,
                        "text/plain": ["<Figure>"],
                    },
                }
            )

    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": {},
        "execution_count": execution_count if include_outputs else None,
        "outputs": outputs,
        "source": _to_source_lines(code),
    }


def build_notebook_dict(
    items: list[CartItem],
    student_name: str = "",
    student_id: str = "",
    doc_title: str = "Bài kiểm tra giữa kỳ - Xử lý ngôn ngữ tự nhiên",
    include_outputs: bool = True,
) -> dict[str, Any]:
    """Gộp tất cả mục trong giỏ thành 1 file .ipynb chuẩn nbformat 4.5, 1 cell Import chung."""
    cells: list[dict[str, Any]] = []

    title_text = doc_title.strip() or "Bài kiểm tra giữa kỳ - Xử lý ngôn ngữ tự nhiên"
    header_lines = [f"# {title_text}"]
    if student_name.strip():
        header_lines.append(f"- **Họ và tên:** {student_name.strip()}")
    if student_id.strip():
        header_lines.append(f"- **MSSV:** {student_id.strip()}")
    cells.append(_make_markdown_cell("\n".join(header_lines), "header_info"))

    exec_counter = 1
    cell_idx = 1

    # Cell 2 & 3: Consolidated imports across all selected cart items
    all_imports = consolidate_imports([item.imports for item in items if item.imports])
    if all_imports:
        cells.append(_make_markdown_cell("## Khai báo thư viện", f"md_imports_{cell_idx}"))
        cell_idx += 1
        cells.append(
            _make_code_cell(
                code="\n".join(all_imports),
                cell_id=f"code_imports_{cell_idx}",
                execution_count=exec_counter if include_outputs else None,
                stdout="",
                images_b64=None,
                include_outputs=include_outputs,
            )
        )
        cell_idx += 1
        exec_counter += 1

    for q_idx, item in enumerate(items, 1):
        clean_title = _clean_item_heading(item.heading)
        cells.append(_make_markdown_cell(f"---\n\n## Câu {q_idx}: {clean_title}", f"item_hdr_{cell_idx}"))
        cell_idx += 1

        for sub_idx, spec in enumerate(item.cells, 1):
            clean_sub = _clean_sub_heading(spec.markdown)
            if clean_sub:
                cells.append(_make_markdown_cell(f"### {q_idx}.{sub_idx}. {clean_sub}", f"md_{cell_idx}"))
                cell_idx += 1

            code_cell = _make_code_cell(
                code=spec.code,
                cell_id=f"code_{cell_idx}",
                execution_count=exec_counter if include_outputs else None,
                stdout=spec.stdout,
                images_b64=spec.images_b64,
                include_outputs=include_outputs,
            )
            cells.append(code_cell)
            cell_idx += 1
            exec_counter += 1

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "cells": cells,
    }


def save_notebook(nb_dict: dict[str, Any], filepath: str) -> None:
    """Lưu dictionary notebook ra file .ipynb UTF-8."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb_dict, f, ensure_ascii=False, indent=2)
