"""Execute every recreated notebook and export HTML copies for easy reading."""
import os
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runtime = ROOT / ".runtime"
os.environ.setdefault("MPLCONFIGDIR", str(runtime / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(runtime / "cache"))
os.environ.setdefault("IPYTHONDIR", str(runtime / "ipython"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(runtime / "jupyter"))

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", help="Execute one notebook filename instead of all notebooks")
    args = parser.parse_args()
    output = ROOT / "outputs/notebook_html"
    output.mkdir(parents=True, exist_ok=True)
    exporter = HTMLExporter()
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    if args.notebook:
        paths = [path for path in paths if path.name == args.notebook]
        if not paths:
            parser.error("Notebook filename not found in notebooks/")
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(notebook, timeout=1200, kernel_name="python3",
                                resources={"metadata": {"path": str(ROOT / "notebooks")}})
        client.execute()
        nbformat.write(notebook, path)
        html, _ = exporter.from_notebook_node(notebook)
        (output / f"{path.stem}.html").write_text(html)
        count = sum(cell.cell_type == "code" for cell in notebook.cells)
        print(f"Executed {path.name}: {count} code cells; saved notebook and HTML", flush=True)


if __name__ == "__main__":
    main()
