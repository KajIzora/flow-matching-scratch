#!/usr/bin/env python3
"""
Convert LaTeX-style delimiters in markdown cells to dollar math (Jupyter-friendly).

Display math:  \\[ ... \\]  ->  $$ ... $$
Inline math:   \\( ... \\)  ->  $ ... $

Usage:
    python notebook_convert_latex_delimiters.py input.ipynb
    python notebook_convert_latex_delimiters.py input.ipynb -o output.ipynb
    python notebook_convert_latex_delimiters.py --txt notes.txt
    python notebook_convert_latex_delimiters.py --txt notes.txt -o out.txt
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any, Dict


def get_cell_source_text(cell: Dict[str, Any]) -> str:
    """Return the cell source as a single string."""
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    if isinstance(source, str):
        return source
    return str(source)


def set_cell_source(cell: Dict[str, Any], text: str) -> None:
    """Write source back; preserve list-vs-string style when possible."""
    src = cell.get("source")
    if isinstance(src, list):
        cell["source"] = [text]
    else:
        cell["source"] = text


# Delimiter backslashes are not themselves escaped (avoid matching \\[ etc.).
_DISPLAY_MATH = re.compile(
    r"(?<!\\)\\\[(.*?)(?<!\\)\\\]",
    re.DOTALL,
)
_INLINE_MATH = re.compile(
    r"(?<!\\)\\\((.*?)(?<!\\)\\\)",
    re.DOTALL,
)


def convert_latex_delimiters(text: str) -> str:
    """
    Replace \\[...\\] with $$...$$ and \\(...\\) with $...$.

    Display blocks are converted first so nested \\(...\\) inside display
    (unusual) is not partially rewritten.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _DISPLAY_MATH.sub(r"$$\1$$", text)
    text = _INLINE_MATH.sub(r"$\1$", text)
    return text


def convert_notebook(notebook: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy with markdown cell sources updated."""
    out = copy.deepcopy(notebook)
    for cell in out.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        original = get_cell_source_text(cell)
        converted = convert_latex_delimiters(original)
        set_cell_source(cell, converted)
    return out


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_latex_delim{input_path.suffix}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Convert \\[ \\] and \\( \\) to $$ and $ in notebook markdown cells "
            "or in a plain text file (--txt)."
        )
    )
    p.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=None,
        help="Path to input .ipynb file",
    )
    p.add_argument(
        "--txt",
        type=Path,
        metavar="FILE",
        default=None,
        help="Convert a plain text file instead of a notebook",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        help=(
            "Path to output file "
            "(default: <name>_latex_delim.ipynb or <name>_latex_delim.txt)"
        ),
    )
    args = p.parse_args()
    if args.txt is not None and args.input is not None:
        p.error("Pass either a notebook path or --txt, not both.")
    if args.txt is None and args.input is None:
        p.error("Provide an input .ipynb file or use --txt FILE.")
    return args


def main() -> None:
    args = parse_args()

    if args.txt is not None:
        input_path: Path = args.txt
        output_path: Path = (
            args.output if args.output else default_output_path(input_path)
        )
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        text = input_path.read_text(encoding="utf-8")
        converted_text = convert_latex_delimiters(text)
        output_path.write_text(converted_text, encoding="utf-8")
        print(f"Wrote text file to: {output_path}")
        return

    input_path = args.input
    if input_path is None:
        raise RuntimeError("internal error: notebook mode without input path")
    output_path = args.output if args.output else default_output_path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if input_path.suffix.lower() != ".ipynb":
        raise ValueError(f"Input file must be an .ipynb file: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        notebook = json.load(f)

    converted = convert_notebook(notebook)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(converted, f, indent=1, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote notebook to: {output_path}")


if __name__ == "__main__":
    main()
