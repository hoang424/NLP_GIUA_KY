from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any


@dataclass
class CellSpec:
    """Dai dien cho mot cap Markdown + Code kem ket qua chay va hinh anh."""
    markdown: str
    code: str
    stdout: str = ""
    images_b64: list[str] = field(default_factory=list)


@dataclass
class CartItem:
    """Dai dien cho mot cau / nhiem vu trong Gio bai nop."""
    id: str
    heading: str
    task_type: str
    cells: list[CellSpec]
    summary: str = ""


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
    """Gop tat ca muc trong gio thanh 1 file .ipynb chuan nbformat 4.5."""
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

    for item in items:
        heading = item.heading.strip() or "Bài làm"
        cells.append(_make_markdown_cell(f"## {heading}", f"item_hdr_{cell_idx}"))
        cell_idx += 1

        for spec in item.cells:
            if spec.markdown.strip():
                md_text = spec.markdown.strip()
                if not md_text.startswith("#"):
                    md_text = f"### {md_text}"
                cells.append(_make_markdown_cell(md_text, f"md_{cell_idx}"))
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
    """Luu dictionary notebook ra file .ipynb UTF-8."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb_dict, f, ensure_ascii=False, indent=2)
