"""Verify/prepare the frozen ICHT snapshot and orchestrate the existing analyses.

No analysis formulas, defaults or scientific functions are implemented here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = 'ICHT_v16_snapshot.zip'
MANIFEST = 'ICHT_v16_snapshot_manifest.json'
EXTRACTED = 'ICHT_v16'


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def snapshot_paths(root):
    folder = Path(root) / 'snapshots'
    return folder / ARCHIVE, folder / MANIFEST, folder / EXTRACTED


def read_manifest(root):
    archive, path, extracted = snapshot_paths(root)
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('snapshot_version') != 'v16' or not archive.is_file():
        raise ValueError('Missing or unsupported v16 snapshot')
    return archive, data, extracted


def verify_snapshot(root):
    archive, manifest, extracted = read_manifest(root)
    if sha256_file(archive) != manifest['archive_sha256']:
        raise ValueError('Snapshot archive checksum mismatch; no files were extracted')
    expected = {item['path']: item for item in manifest['files']}
    if len(expected) != len(manifest['files']):
        raise ValueError('Duplicate snapshot manifest paths')
    with ZipFile(archive) as source:
        if len(source.namelist()) != len(expected) or set(source.namelist()) != set(expected):
            raise ValueError('Snapshot archive/member inventory mismatch')
        for info in source.infolist():
            relative = PurePosixPath(info.filename)
            if (relative.is_absolute() or '..' in relative.parts or '\\' in info.filename
                    or ':' in info.filename or info.is_dir()
                    or (info.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError('Unsafe snapshot member path')
            record = expected[info.filename]
            digest = hashlib.sha256()
            with source.open(info) as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(block)
            if info.file_size != record['bytes'] or digest.hexdigest() != record['sha256']:
                raise ValueError(f'Snapshot member checksum mismatch: {info.filename}')
    return archive, manifest, extracted


def prepare_snapshot(root):
    archive, manifest, extracted = verify_snapshot(root)
    def destination(name):
        target = extracted / name
        if not target.resolve().is_relative_to(extracted.absolute()):
            raise ValueError(f'Snapshot destination escapes its reference directory: {target}')
        return target
    # Check every existing file before writing anything. A changed input is kept.
    for record in manifest['files']:
        target = destination(record['path'])
        if target.exists() and (not target.is_file() or sha256_file(target) != record['sha256']):
            raise ValueError(f'Existing snapshot file differs and was preserved: {target}')
    with ZipFile(archive) as source:
        for record in manifest['files']:
            target = destination(record['path'])
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.snapshot-', delete=False) as output:
                    temporary = Path(output.name)
                    with source.open(record['path']) as handle:
                        for block in iter(lambda: handle.read(1024 * 1024), b''):
                            output.write(block)
                if target.exists():
                    raise ValueError(f'Target appeared during extraction; preserved: {target}')
                os.replace(temporary, target)
                temporary = None
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    return extracted


def plan(root, backend='cpu', first='0.0', through='7', python=None, patent_python=None):
    root = Path(root).resolve()
    python = python or sys.executable
    patent_python = patent_python or str(root / "env4_patent_v16" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    if first == '6.2g' or through == '6.2g':
        backend = 'gpu'
    patent = '6.2g' if backend == 'gpu' else '6.2'
    if first in {'6.2', '6.2g'}:
        first = patent
    if through in {'6.2', '6.2g'}:
        through = patent
    steps = [
        ('0.0', 'step0a_download_surechembl.py'),
        ('1', 'step1_standardization_descriptors_ro5.py'),
        ('2', 'step2_scaffolds_diversity_networks.py'),
        ('3', 'step3_chemical_space_dimensionality_reduction.py'),
        ('4', 'step4_clustering_bitbirch_isim_pac.py'),
        ('5.0', 'step5.0_structural_novelty_dcns_calibration.py'),
        ('5.1', 'step5.1_dcns_weight_sensitivity.py'),
        ('5.2', 'step5.2_neighbor_verification_local_density.py'),
        ('5.3', 'step5.3_calibration_anchor_stability.py'),
        ('5.4', 'step5.4_external_validation_chembl.py'),
        ('6.1', 'step6.1_patent_coverage_surechembl.py'),
        (patent, f'step{patent}_patent_novelty_pdcns.py'),
        ('7', 'step7_dcns_ranking_patent_case_study.py'),
    ]
    ids = [step for step, _ in steps]
    if ids.index(first) > ids.index(through):
        raise ValueError('--from-step must not follow --through-step')
    selected = steps[ids.index(first):ids.index(through) + 1]
    curated = root / 'snapshots' / EXTRACTED / 'data/results - step5.4/01 - dataset/curated_external.csv'
    commands = []
    for step, script in selected:
        path = root / script
        if not path.is_file():
            raise FileNotFoundError(path)
        selected_python = patent_python if step in {'6.2', '6.2g'} else python
        if step == '0.0':
            command = [selected_python, '-u', str(path)]
        else:
            command = [selected_python, '-u', str(root / 'step0n_run_module.py'),
                       '--log', str(root / 'logs' / f'step{step}.log'),
                       '--resume-existing', str(path)]
        if step == '5.4':
            command += ['--curated', str(curated)]
        if step == '7' and backend == 'gpu':
            command += ['--step62', str(root / 'results - step6.2g')]
        commands.append((step, command))
    return commands


def verify_source_checkout(root):
    # Load only the read-only packaging verifier, never scientific step modules.
    import runpy
    verifier = Path(__file__).with_name('verify_source_integrity.py')
    return runpy.run_path(str(verifier))['verify_sources'](root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--analysis-python', default=os.environ.get('V16_ANALYSIS_PYTHON', sys.executable))
    parser.add_argument('--patent-python', default=os.environ.get('V16_PATENT_PYTHON'))
    parser.add_argument('--patent-profile', choices=['analysis', 'patent-v16'], default='patent-v16')
    choices = ['0.0', '1', '2', '3', '4', '5.0', '5.1', '5.2', '5.3', '5.4', '6.1', '6.2', '6.2g', '7']
    parser.add_argument('--from-step', choices=choices, default='0.0')
    parser.add_argument('--through-step', choices=choices, default='7')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-environments', action='store_true', help='Read-only environment and saved-reference checks; no extraction or analyses')
    mode.add_argument('--dry-run', action='store_true', help='Print commands without extraction or execution')
    mode.add_argument('--verify-only', action='store_true', help='Verify every archived member without extraction')
    mode.add_argument('--prepare-only', action='store_true', help='Verify and extract reference data; no analyses')
    args = parser.parse_args(argv)
    if args.verify_only:
        count = verify_source_checkout(ROOT)
        print(f"Verified v16 source integrity: {count} protected files.")
        _, manifest, _ = verify_snapshot(ROOT)
        print(f"Verified v16 snapshot: {len(manifest['files'])} files. No analyses executed.")
        return 0
    if args.prepare_only:
        print('Prepared frozen reference data:', prepare_snapshot(ROOT))
        return 0
    commands = plan(ROOT, args.backend, args.from_step, args.through_step, args.analysis_python, args.patent_python)
    if args.dry_run:
        for step, command in commands:
            print(f'[PLAN] Step {step}: {shlex.join(command)}')
        print('No files extracted and no commands executed.')
        return 0
    verify_source_checkout(ROOT)
    import runpy
    environments = runpy.run_path(str(Path(__file__).with_name('environment_v16.py')))
    checks = environments['check_plan'](ROOT, commands, args.patent_profile)
    for check in checks:
        print(f"[ENV] Step {check['step']}: {check['profile']}, RDKit {check['rdkit']}, {check['python']}")
    if args.check_environments:
        print('Environment checks passed. No files extracted and no analyses executed.')
        return 0
    prepare_snapshot(ROOT)
    for step, command in commands:
        print(f'[RUN] Step {step}', flush=True)
        code = subprocess.call(command, cwd=ROOT)
        if code:
            return code
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
