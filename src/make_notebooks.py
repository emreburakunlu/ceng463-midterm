"""Build one notebook per question script (cells are separated by '# %%' markers)."""
import re
import sys
from pathlib import Path
import nbformat as nbf

SRC = Path(__file__).resolve().parent
NB = SRC.parent / "notebooks"
NB.mkdir(exist_ok=True)

only = set(sys.argv[1:])
for script in sorted(SRC.glob("q[0-9]_*.py")):
    if only and script.stem not in only:
        continue
    text = script.read_text()
    cells = []
    for chunk in re.split(r"^# %%", text, flags=re.M):
        chunk = chunk.strip("\n")
        if not chunk.strip():
            continue
        if chunk.startswith(" [markdown]"):
            md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n")[1:])
            cells.append(nbf.v4.new_markdown_cell(md))
        else:
            cells.append(nbf.v4.new_code_cell(chunk.strip("\n")))
    cells.insert(0, nbf.v4.new_code_cell("import sys; sys.path.insert(0, '../src')"))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = NB / (script.stem + ".ipynb")
    nbf.write(nb, out)
    print("wrote", out)
