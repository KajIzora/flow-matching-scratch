#!/usr/bin/env python3
"""
Split markdown cells in a Jupyter notebook wherever there is a blank line.

Usage:
    python split_notebook_markdown.py input.ipynb
    python split_notebook_markdown.py input.ipynb -o output.ipynb
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List


def get_cell_source_text(cell: Dict[str, Any]) -> str:
    """Return the cell source as a single string."""
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    if isinstance(source, str):
        return source
    return str(source)


def split_on_blank_lines(text: str) -> List[str]:
    """
    Split text wherever there is a blank line.

    A blank line means a line containing only whitespace.
    Consecutive blank lines are treated as a single separator.
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip leading/trailing newlines so we do not create empty cells
    text = text.strip("\n")
    if not text:
        return []

    # Split on one or more blank lines
    parts = re.split(r"\n\s*\n+", text)

    # Remove any empty chunks after splitting while preserving internal spacing
    normalized: List[str] = []
    for part in parts:
        if not part.strip():
            continue
        normalized_part = normalize_chunk(part)
        if normalized_part:
            normalized.append(normalized_part)
    return normalized


def normalize_chunk(text: str) -> str:
    """Normalize a chunk for notebook cell output."""
    body = text.strip("\n")
    if not body.strip():
        return ""
    return body + "\n"


def is_heading_line(line: str) -> bool:
    """True for markdown heading lines like #, ##, ###, etc."""
    return bool(re.match(r"^\s*#{1,}.*$", line))


def is_horizontal_rule_line(line: str) -> bool:
    """True for markdown horizontal rules like --- or * * *."""
    return bool(re.match(r"^\s*(?:---|\*\s*\*\s*\*)\s*$", line))


def is_top_level_bullet_line(line: str) -> bool:
    """True for top-level bullet lines beginning with '-' or '*'."""
    return bool(re.match(r"^[-*](?:\s|$)", line))


def is_top_level_numbered_line(line: str) -> bool:
    """True for top-level numbered list lines like '1. item'."""
    return bool(re.match(r"^\d+\.\s", line))


def is_structural_split_line(line: str) -> bool:
    """True if this line starts a structural chunk boundary."""
    return (
        is_heading_line(line)
        or is_horizontal_rule_line(line)
        or is_top_level_bullet_line(line)
        or is_top_level_numbered_line(line)
    )


def split_text_with_structural_rules(text: str) -> List[str]:
    """
    Split plain markdown text using structural line rules:
      - Heading lines (#, ##, ...)
      - Horizontal rule lines (--- or * * *)
      - Top-level bullet items (-, *)
      - Top-level numbered items (1., 2., ...)

    Non-structural text still splits on blank lines.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not text:
        return []

    lines = text.split("\n")
    chunks: List[str] = []
    text_buffer: List[str] = []

    def flush_text_buffer() -> None:
        if not text_buffer:
            return
        buffered_text = "\n".join(text_buffer).strip("\n")
        text_buffer.clear()
        if not buffered_text.strip():
            return
        chunks.extend(split_on_blank_lines(buffered_text))

    i = 0
    while i < len(lines):
        line = lines[i]

        # Heading and horizontal rules are standalone cells.
        if is_heading_line(line) or is_horizontal_rule_line(line):
            flush_text_buffer()
            normalized = normalize_chunk(line)
            if normalized:
                chunks.append(normalized)
            i += 1
            continue

        # Top-level bullet and numbered items start their own cell and include
        # any following non-top-level-structural lines.
        if is_top_level_bullet_line(line) or is_top_level_numbered_line(line):
            flush_text_buffer()
            block_lines = [line]
            i += 1
            while i < len(lines) and not is_structural_split_line(lines[i]):
                block_lines.append(lines[i])
                i += 1
            normalized = normalize_chunk("\n".join(block_lines))
            if normalized:
                chunks.append(normalized)
            continue

        text_buffer.append(line)
        i += 1

    flush_text_buffer()
    return chunks


def split_math_and_text_chunks(text: str) -> List[str]:
    """
    Split text into alternating plain-text and display-math (`$$...$$`) chunks.

    Each `$$...$$` chunk is isolated as its own chunk. If punctuation immediately
    follows the closing `$$` (for example `$$x$$.`), that punctuation is kept with
    the math chunk so it does not become a standalone text cell.
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.strip("\n")
    if not text:
        return []

    chunks: List[str] = []
    idx = 0
    punctuation_suffix = ".,;:!?)\]}\"'"

    while idx < len(text):
        start = text.find("$$", idx)
        if start == -1:
            tail = text[idx:]
            if tail:
                chunks.append(tail)
            break

        # Text before math block
        if start > idx:
            chunks.append(text[idx:start])

        end = text.find("$$", start + 2)
        if end == -1:
            # Unmatched opening delimiter: keep the rest as text
            chunks.append(text[start:])
            break

        math_end = end + 2

        # Keep immediate punctuation with the math chunk.
        while math_end < len(text) and text[math_end] in punctuation_suffix:
            math_end += 1

        chunks.append(text[start:math_end])
        idx = math_end

    return chunks


def split_markdown_source(source_text: str) -> List[str]:
    """
    Split markdown source into cell chunks using:
      1) display math delimiters (`$$...$$`) as hard boundaries
      2) blank lines for non-math text
    """
    chunks: List[str] = []
    for piece in split_math_and_text_chunks(source_text):
        piece_no_newlines = piece.strip("\n")
        if not piece_no_newlines.strip():
            continue

        piece_for_detection = piece_no_newlines.lstrip()
        if piece_for_detection.startswith("$$") and "$$" in piece_for_detection[2:]:
            normalized = normalize_chunk(piece_no_newlines)
            if normalized:
                chunks.append(normalized)
        else:
            chunks.extend(split_text_with_structural_rules(piece_no_newlines))

    return chunks


def make_markdown_cell_from_template(template_cell: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Create a new markdown cell using the original cell as a template."""
    new_cell = copy.deepcopy(template_cell)
    new_cell["source"] = [text]
    return new_cell


def split_markdown_cells(notebook: Dict[str, Any]) -> Dict[str, Any]:
    """Return a new notebook dict with markdown cells split on text/math boundaries."""
    new_notebook = copy.deepcopy(notebook)
    new_cells: List[Dict[str, Any]] = []

    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "markdown":
            new_cells.append(copy.deepcopy(cell))
            continue

        source_text = get_cell_source_text(cell)
        chunks = split_markdown_source(source_text)

        if not chunks:
            # Preserve empty markdown cells as-is
            new_cells.append(copy.deepcopy(cell))
            continue

        for chunk in chunks:
            new_cells.append(make_markdown_cell_from_template(cell, chunk))

    new_notebook["cells"] = new_cells
    return new_notebook


def default_output_path(input_path: Path) -> Path:
    """Generate a default output file path."""
    return input_path.with_name(f"{input_path.stem}_split{input_path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split markdown cells in a Jupyter notebook on blank lines."
    )
    parser.add_argument("input", type=Path, help="Path to input .ipynb file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Path to output .ipynb file (default: inputname_split.ipynb)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path: Path = args.input
    output_path: Path = args.output if args.output else default_output_path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.suffix.lower() != ".ipynb":
        raise ValueError(f"Input file must be an .ipynb file: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        notebook = json.load(f)

    split_notebook = split_markdown_cells(notebook)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(split_notebook, f, indent=1, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote split notebook to: {output_path}")


if __name__ == "__main__":
    main()