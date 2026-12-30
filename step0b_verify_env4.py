"""Check a selected v16 environment; never install packages or run analyses."""
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    sys.argv[1:] = ['check', *sys.argv[1:]]
    runpy.run_path(str(Path(__file__).resolve().parent / 'reproducibility/environment_v16.py'), run_name='__main__')
