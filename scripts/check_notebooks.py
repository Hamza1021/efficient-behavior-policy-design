"""Run saved-result cells in separate Python processes, without writing notebooks."""
import json
import subprocess
import sys
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / 'notebooks'
if __name__ == '__main__':
    if len(sys.argv) == 1:
        paths = sorted(folder.glob('Part_*.ipynb'))
        if len(paths) != 4:
            raise RuntimeError('Expected four notebooks')
        for path in paths:
            subprocess.run([sys.executable, __file__, path.name], cwd=folder, check=True)
            print('PASS', path.name, flush=True)
    else:
        path = folder / sys.argv[1]
        cells = json.loads(path.read_text(encoding='utf-8'))['cells']
        scope = {'__name__': '__main__'}
        for i, cell in enumerate(cells):
            if cell['cell_type'] == 'code':
                code = ''.join(cell['source'])
                if 'RECOMPUTE = True' in code:
                    raise RuntimeError('Restore archived mode first')
                exec(compile(code, f'{path.name} cell {i}', 'exec'), scope)
