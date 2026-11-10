"""Execute in order using this project's Python; preserve outputs for review."""
import json
import argparse
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
kernel_root = root / '.venv' / 'share' / 'jupyter'
kernel = kernel_root / 'kernels' / 'team-project'
kernel.mkdir(parents=True, exist_ok=True)
(kernel / 'kernel.json').write_text(json.dumps({
    'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
    'display_name': 'Time series project', 'language': 'python'}))
os.environ['JUPYTER_PATH'] = str(kernel_root)
os.environ['MPLBACKEND'] = 'module://matplotlib_inline.backend_inline'
paths = sorted((root / 'notebooks').glob('*.ipynb'))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--notebook', choices=[p.name for p in paths], help='Execute only this notebook')
args = parser.parse_args()
if args.notebook:
    paths = [p for p in paths if p.name == args.notebook]
for path in paths:
    print('Executing ' + path.name, flush=True)
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            compile(cell.source, str(path), 'exec')
    try:
        NotebookClient(nb, timeout=600, kernel_name='team-project', resources={'metadata': {'path':str(root)}}).execute()
    finally:
        nbformat.write(nb, path)
    print('PASS ' + path.name, flush=True)
