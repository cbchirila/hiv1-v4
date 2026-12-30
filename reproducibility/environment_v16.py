"""Read-only environment preflight and non-destructive setup for manuscript v16."""
import argparse
import csv
import gzip
import hashlib
import importlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'reproducibility/environment_profiles_v16.json'
MODULES = ('numpy', 'pandas', 'scipy', 'sklearn', 'rdkit', 'matplotlib',
           'seaborn', 'statsmodels', 'networkx', 'PIL', 'umap', 'openTSNE',
           'ugtm', 'bblean', 'requests', 'FPSim2', 'duckdb', 'plotly',
           'pyarrow', 'kaleido', 'psutil')


def version_tuple(value):
    value = str(value).strip()
    if not re.fullmatch(r'\d+\.\d+\.\d+', value):
        raise ValueError(f'Unsupported RDKit version format: {value}')
    return tuple(int(part) for part in value.split('.'))


def profile(root, name):
    data = json.loads((Path(root) / CONFIG).read_text(encoding='utf-8'))
    if data.get('version') != 1 or name not in data['profiles']:
        raise ValueError(f'Unknown v16 environment profile: {name}')
    return data['profiles'][name]


def environment_python(folder):
    return Path(folder) / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def lock_path(root, name):
    settings = profile(root, name)
    return Path(root) / settings['locks']['windows' if os.name == 'nt' else 'linux']


def validate_probe(observed, expected, backend='cpu'):
    errors = []
    if observed['python'].split('.')[:2] != expected['python_series'].split('.'):
        errors.append(f"Python {expected['python_series']} required; found {observed['python']}")
    if version_tuple(observed['rdkit']) != version_tuple(expected['rdkit']):
        errors.append(f"RDKit {expected['rdkit']} required; found {observed['rdkit']}")
    if observed.get('rdkit_distribution') and version_tuple(observed['rdkit_distribution']) != version_tuple(expected['rdkit']):
        errors.append('Installed RDKit distribution and selected profile disagree')
    if backend == 'gpu' and not observed.get('pycuda_importable'):
        errors.append('GPU route requires a separately prepared CUDA/PyCUDA installation; no CPU fallback is performed')
    if errors:
        raise ValueError('; '.join(errors) + '. Existing environments and checkpoints were not changed.')
    return observed


def probe_current(root, name, backend='cpu', strict_lock=False):
    expected = profile(root, name)
    from rdkit import rdBase
    try:
        rdkit_distribution = metadata.version('rdkit')
    except metadata.PackageNotFoundError:
        rdkit_distribution = None
    observed = {'python': sys.version.split()[0], 'python_executable': sys.executable,
                'rdkit': rdBase.rdkitVersion, 'rdkit_distribution': rdkit_distribution,
                'pycuda_importable': False}
    if backend == 'gpu':
        # Do not import pycuda.autoinit or create a CUDA context during preflight.
        try:
            importlib.import_module('pycuda.driver')
            observed['pycuda_importable'] = True
        except ImportError:
            pass
    validate_probe(observed, expected, backend)
    failures = []
    for module in MODULES:
        try:
            importlib.import_module(module)
        except Exception as exc:
            failures.append(f'{module}: {exc}')
    if strict_lock:
        for line in lock_path(root, name).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            package, wanted = line.strip().split('==', 1)
            try:
                actual = metadata.version(package)
            except metadata.PackageNotFoundError:
                failures.append(f'{package}: missing')
                continue
            if actual != wanted:
                failures.append(f'{package}: expected {wanted}, found {actual}')
    if failures:
        raise ValueError('Environment dependency check failed: ' + '; '.join(failures)
                         + '. No packages were installed, upgraded or removed.')
    return observed


def probe_python(root, python, name, backend='cpu', strict_lock=False):
    command = [str(python), '-B', str(Path(__file__).resolve()), 'probe',
               '--profile', name, '--backend', backend]
    if strict_lock:
        command.append('--strict-lock')
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise ValueError(f'Environment check failed for {python}: '
                         + (result.stderr.strip() or result.stdout.strip()))
    observed = json.loads(result.stdout)
    return validate_probe(observed, profile(root, name), backend)


def checked_child(folder, filename):
    if Path(filename).name != filename or '\\' in filename:
        raise ValueError('Unsafe checkpoint filename; existing data preserved')
    return Path(folder) / filename


def read_reference_metadata(folder):
    """Read only the committed metadata block; never invoke cache recovery/writers."""
    folder = Path(folder)
    if not folder.exists() or not any(folder.iterdir()):
        return None
    index = folder / '001_file_index.csv.gz'
    if not index.is_file():
        raise ValueError(f'Reference checkpoint has no filename index: {folder}. Preserved unchanged.')
    with gzip.open(index, 'rt', encoding='utf-8', newline='') as handle:
        names = {row['logical_name']: row['filename'] for row in csv.DictReader(handle)}
    if 'csv_blocks.csv.gz' not in names:
        raise ValueError(f'Reference checkpoint has no committed block index: {folder}')
    blocks = checked_child(folder, names['csv_blocks.csv.gz'])
    with gzip.open(blocks, 'rt', encoding='utf-8', newline='') as handle:
        records = [row for row in csv.DictReader(handle)
                   if row['logical_name'] == '100_reference_metadata.csv.gz']
    if len(records) != 1:
        raise ValueError(f'Reference metadata is missing or ambiguous: {folder}. Preserved unchanged.')
    record = records[0]
    if json.loads(record['fields_json']) != ['key', 'value']:
        raise ValueError('Unexpected reference metadata schema')
    offset, count = int(record['offset']), int(record['nbytes'])
    if offset < 0 or not 0 < count <= 8 * 1024 * 1024:
        raise ValueError('Invalid reference metadata block extent')
    with checked_child(folder, record['filename']).open('rb') as handle:
        handle.seek(offset); compressed = handle.read(count)
    if len(compressed) != count:
        raise ValueError('Truncated reference metadata; existing data preserved')
    rows = list(csv.reader(io.StringIO(gzip.decompress(compressed).decode('utf-8'), newline='')))
    if offset == 0:
        header = rows.pop(0)
        if header != ['_block_id', '_batch_id', '_logical_name', '_revision', 'key', 'value']:
            raise ValueError('Unexpected grouped reference metadata header')
    if len(rows) != int(record['nrows']):
        raise ValueError('Reference metadata row count mismatch')
    for row in rows:
        if (len(row) != 6 or row[0] != record['block_id']
                or row[2] != record['logical_name'] or row[3] != record['revision']):
            raise ValueError('Reference metadata block identity mismatch')
    pairs = [(row[4], row[5]) for row in rows]
    payload = io.StringIO(newline='')
    writer = csv.writer(payload); writer.writerow(['key', 'value']); writer.writerows(pairs)
    if hashlib.sha256(payload.getvalue().encode('utf-8')).hexdigest() != record['sha256']:
        raise ValueError('Reference metadata checksum mismatch; preserved unchanged')
    values = dict(pairs)
    if len(values) != len(pairs) or not values.get('rdkit'):
        raise ValueError('Reference metadata has no unique RDKit version')
    return values


def check_saved_version(root, step, rdkit):
    output = Path(root) / ('results - step' + step)
    if step in {'6.2', '6.2g'}:
        meta = read_reference_metadata(output / '00 - reference and cache')
        if meta is not None and version_tuple(meta['rdkit']) != version_tuple(rdkit):
            raise ValueError(f'Step {step} checkpoint requires RDKit {meta["rdkit"]}; selected interpreter has {rdkit}. '
                             'Use the original environment or select the matching --patent-profile/--patent-python. '
                             'No checkpoint was changed and no calculation was started.')
        if meta is None and output.exists() and any(output.rglob('*')):
            raise ValueError(f'Step {step} has saved outputs but no readable full-reference checkpoint. '
                             'Preserve the tree; selected snapshot exports are not resumable working data.')
    if step == '3':
        path = output / '10 - execution/run_config.json'
        if path.is_file():
            saved = json.loads(path.read_text(encoding='utf-8')).get('versions', {}).get('rdkit')
            if saved and version_tuple(saved) != version_tuple(rdkit):
                raise ValueError(f'Step 3 checkpoint requires RDKit {saved}; selected interpreter has {rdkit}. Preserved unchanged.')


def check_plan(root, commands, patent_profile='patent-v16'):
    seen = {}; report = []
    for step, command in commands:
        name = patent_profile if step in {'6.2', '6.2g'} else 'analysis'
        backend = 'gpu' if step == '6.2g' else 'cpu'
        key = (command[0], name, backend)
        if key not in seen:
            seen[key] = probe_python(root, command[0], name, backend)
        observed = seen[key]
        check_saved_version(root, step, observed['rdkit'])
        report.append({'step': step, 'profile': name, 'python': command[0], 'rdkit': observed['rdkit']})
    return report


def setup_environment(root, name='analysis', folder=None, check_only=False, plan_only=False):
    root = Path(root).resolve()
    destination = Path(folder) if folder else root / profile(root, name)['default_environment']
    if not destination.is_absolute():
        destination = root / destination
    python = environment_python(destination)
    lock = lock_path(root, name)
    commands = [[sys.executable, '-m', 'venv', str(destination)],
                [str(python), '-m', 'pip', 'install', '-r', str(lock)],
                [str(python), '-m', 'pip', 'check']]
    if plan_only:
        return {'profile': name, 'environment': str(destination), 'existing': destination.exists(),
                'action': 'verify only; never modify an existing environment' if destination.exists() else 'create new environment',
                'commands_for_new_environment_only': commands}
    # Never install from an unverified profile or edited lock.
    import runpy
    verifier = runpy.run_path(str(root / 'reproducibility/verify_source_integrity.py'))
    verifier['verify_sources'](root)
    if destination.exists():
        if not python.is_file():
            raise ValueError(f'Existing directory is not a complete environment: {destination}. Preserved unchanged; choose another --env.')
        probe_python(root, python, name)
        return {'profile': name, 'environment': str(destination), 'action': 'existing environment verified; no packages changed'}
    if check_only:
        raise ValueError(f'Environment not found: {destination}. No directory was created.')
    if sys.version_info[:2] != (3, 11):
        raise ValueError('Use Python 3.11 to create a new analysis environment. Nothing was created.')
    if not lock.is_file():
        raise ValueError(f'Missing immutable lock file: {lock}')
    for command in commands:
        subprocess.run(command, cwd=root, check=True)
    probe_python(root, python, name, strict_lock=True)
    return {'profile': name, 'environment': str(destination), 'action': 'new environment created and verified'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['setup', 'check', 'probe'])
    parser.add_argument('--profile', choices=['analysis', 'patent-v16'], default='analysis')
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--env', type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--strict-lock', action='store_true')
    args = parser.parse_args(argv)
    if args.action == 'setup':
        result = setup_environment(ROOT, args.profile, args.env, args.check_only, args.plan)
    else:
        result = probe_current(ROOT, args.profile, args.backend, args.strict_lock)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc))
