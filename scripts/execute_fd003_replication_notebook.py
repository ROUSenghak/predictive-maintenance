"""Execute only Notebook 14 with the invoking pinned interpreter."""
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
path = root / 'notebooks/14_fd003_history_replication.ipynb'
notebook = nbformat.read(path, as_version=4)
with tempfile.TemporaryDirectory(prefix='fd003-replication-kernel-') as temporary:
    location = Path(temporary) / 'kernels/fd003-replication'
    location.mkdir(parents=True)
    (location / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'FD003 pinned runtime', 'language': 'python'}))
    os.environ['JUPYTER_PATH'] = temporary + os.pathsep + os.environ.get('JUPYTER_PATH', '')
    NotebookClient(notebook, timeout=180, kernel_name='fd003-replication',
                   resources={'metadata': {'path': str(root / 'notebooks')}}).execute()
nbformat.validate(notebook)
figures = sum('image/png' in output.get('data', {}) for cell in notebook.cells for output in cell.get('outputs', []))
assert figures == 3, figures
nbformat.write(notebook, path)
html, _ = HTMLExporter().from_notebook_node(notebook)
destination = root / 'reports/notebook-html' / f'{path.stem}.html'
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(html)
print(f'Executed {path.name}; {figures} embedded figures; HTML: {destination}')
