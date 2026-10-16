"""Optional Colab shell bootstrap; preserves the hosted notebook kernel's packages.

Run from the uploaded/cloned repository: !python scripts/colab_setup.py
Then use !.venv/bin/python ... for the documented experiment commands.
No experiment is run by this setup script. Cloud execution has not been validated here.
"""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
subprocess.run([sys.executable, '-m', 'pip', 'install', 'uv==0.12.23'], check=True)
subprocess.run([sys.executable, '-m', 'uv', 'python', 'install', '3.13.15'], cwd=root, check=True)
subprocess.run([sys.executable, '-m', 'uv', 'venv', '--python', '3.13.15', '.venv'], cwd=root, check=True)
python = root/'.venv/bin/python'
subprocess.run([sys.executable, '-m', 'uv', 'pip', 'install', '--python', str(python),
                '--index-strategy', 'unsafe-best-match', '-r', 'requirements-dev.txt'], cwd=root, check=True)
subprocess.run([sys.executable, '-m', 'uv', 'pip', 'install', '--python', str(python), '--no-deps', '-e', '.'], cwd=root, check=True)
print('Use .venv/bin/python for experiments and scripts/execute_notebooks.py; the hosted UI kernel is unchanged.')
