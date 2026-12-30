import importlib
import sys

MODULES = ('numpy', 'pandas', 'scipy', 'sklearn', 'rdkit', 'matplotlib',
           'seaborn', 'statsmodels', 'networkx', 'PIL', 'umap', 'openTSNE',
           'ugtm', 'bblean', 'requests', 'FPSim2', 'duckdb', 'plotly',
           'pyarrow', 'kaleido', 'psutil')
if sys.version_info[:2] != (3, 11):
    raise SystemExit('Python 3.11 required')
failed = []
for name in MODULES:
    try:
        importlib.import_module(name)
        print(f'OK: {name}')
    except Exception as exc:
        failed.append(name)
        print(f'FAILED: {name}: {exc}')
if failed:
    raise SystemExit('Failed imports: ' + ', '.join(failed))
print('All dependency imports passed.')
