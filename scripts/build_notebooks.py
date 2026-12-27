# MIT License
# Copyright (c) 2026 Tiraphap Fakthong
# See LICENSE file for full license text.
"""Build the Jupyter notebooks (.ipynb) from the chapter scripts (.py).

Each chapter script is the single source for its notebook. The script is ordinary
Python in "percent" format (also read by Jupytext, VS Code and Spyder):

    # %% [markdown]     starts a text cell; every following line is a comment line
                        ("# text" or a bare "#"), and the leading "# " is removed
    # %%                starts a code cell

Text before the first marker (the licence header) stays in the .py file only.
Notebooks are written without outputs, so the same script always gives the same file.

Usage (from the repository root or from scripts/):

    python scripts/build_notebooks.py                 # rebuild every Chap*.py
    python scripts/build_notebooks.py Chap1_OLS.py    # rebuild one chapter
"""
import glob
import json
import os
import re
import sys


def build(src: str) -> dict:
    cells, kind, buf = [], None, []

    def flush():
        nonlocal buf
        if kind is None:
            buf = []
            return
        while buf and not buf[-1].strip():
            buf.pop()
        while buf and not buf[0].strip():
            buf.pop(0)
        if buf:
            if kind == "markdown":
                lines = []
                for ln in buf:
                    if ln.startswith("# "):
                        lines.append(ln[2:])
                    elif ln.rstrip() in ("#", ""):
                        lines.append("")
                    else:
                        raise SystemExit(f"text cell line must start with '# ': {ln!r}")
                text = "\n".join(lines)
                cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
            else:
                text = "\n".join(buf)
                cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                              "source": text.splitlines(keepends=True)})
        buf = []

    for ln in src.replace("\r\n", "\n").split("\n"):
        m = re.match(r"^# %%(.*)$", ln)
        if m:
            flush()
            kind = "markdown" if "[markdown]" in m.group(1) else "code"
            continue
        buf.append(ln)
    flush()
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def convert(path: str) -> None:
    out = os.path.splitext(path)[0] + ".ipynb"
    with open(path, encoding="utf-8") as f:
        nb = build(f.read())
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")
    n_text = sum(c["cell_type"] == "markdown" for c in nb["cells"])
    n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
    print(f"{os.path.basename(out)}: {n_text} text cells, {n_code} code cells")


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    names = sys.argv[1:] or sorted(glob.glob(os.path.join(here, "Chap*.py")))
    for name in names:
        path = name if os.path.isabs(name) or os.path.exists(name) else os.path.join(here, name)
        convert(path)


if __name__ == "__main__":
    main()
