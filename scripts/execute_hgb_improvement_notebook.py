"""Execute only Notebook 13 with this interpreter; do not rerun earlier notebooks."""
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from fd001.data import project_root


root = project_root()
path = root / "notebooks/13_hgb_improvement_experiments.ipynb"
notebook = nbformat.read(path, as_version=4)
with tempfile.TemporaryDirectory(prefix="fd001-improvements-kernel-") as temporary:
    location = Path(temporary) / "kernels/fd001-improvements"
    location.mkdir(parents=True)
    (location / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "FD001 verified runtime", "language": "python"}))
    os.environ["JUPYTER_PATH"] = temporary + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    NotebookClient(notebook, timeout=120, kernel_name="fd001-improvements",
                   resources={"metadata": {"path": str(root / "notebooks")}}).execute()
nbformat.validate(notebook)
figure_count = sum("image/png" in output.get("data", {})
                   for cell in notebook.cells for output in cell.get("outputs", []))
assert figure_count == 6
nbformat.write(notebook, path)
html, _ = HTMLExporter().from_notebook_node(notebook)
html_dir = root / "reports/notebook-html"
html_dir.mkdir(parents=True, exist_ok=True)
(html_dir / f"{path.stem}.html").write_text(html)
print(f"Executed {path.name}; retained {figure_count} embedded figures and an HTML preview.")
