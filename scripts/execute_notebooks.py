"""Execute only the new research narratives, using this interpreter as the kernel."""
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
names = sorted(p for p in (root/'notebooks').glob('*.ipynb') if 7 <= int(p.name[:2]) <= 11)
if len(names) != 5:
    raise ValueError('Expected exactly Notebooks 07–11; originals are never executed or rewritten here.')
with tempfile.TemporaryDirectory(prefix='fd001-kernel-') as temporary:
    location = Path(temporary)/'kernels/fd001-verified'
    location.mkdir(parents=True)
    (location/'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                                  'display_name': 'FD001 verified runtime', 'language': 'python'}))
    os.environ['JUPYTER_PATH'] = temporary+os.pathsep+os.environ.get('JUPYTER_PATH', '')
    html_dir = root/'reports/notebook-html'
    html_dir.mkdir(parents=True, exist_ok=True)
    for path in names:
        notebook = nbformat.read(path, as_version=4)
        NotebookClient(notebook, timeout=120, kernel_name='fd001-verified', resources={'metadata': {'path': str(root)}}).execute()
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        html, _ = HTMLExporter().from_notebook_node(notebook)
        (html_dir/f'{path.stem}.html').write_text(html)
        print(f'Executed and rendered {path.name}', flush=True)
