"""Read-only verification of the exact source/input bytes approved for v16."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

MANIFEST = 'reproducibility/source_integrity_v16.json'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify_sources(root):
    root = Path(root)
    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        raise ValueError(f'Missing source manifest: {manifest_path}. No analyses started.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('version') != 'v16-source-bytes-1':
        raise ValueError('Unsupported source-integrity manifest. No analyses started.')
    records = manifest['files']
    problems = []
    for name, record in records.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name:
            raise ValueError('Invalid source manifest path. No analyses started.')
        path = root / name
        if not path.is_file():
            problems.append(f'{name}: missing')
            continue
        data = path.read_bytes()
        if len(data) != record['bytes'] or sha256(data) != record['sha256']:
            reason = ('line endings changed' if sha256(data.replace(b'\r\n', b'\n'))
                      == record['lf_sha256'] else 'content changed')
            problems.append(f'{name}: {reason}')
    registry_path = root / 'checkpoint_source_compatibility.json'
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text(encoding='utf-8'))
        expected = registry.get('files', {})
        actual = {p.name for p in root.glob('*.py') if p.is_file()}
        if actual != set(expected):
            problems.append('root Python inventory differs from the checkpoint registry')
        for name, record in expected.items():
            path = root / name
            if not path.is_file() or sha256(path.read_bytes()) != record['current_sha256']:
                problems.append(f'{name}: checkpoint source signature does not match')
    else:
        problems.append('checkpoint_source_compatibility.json: missing')
    if problems:
        raise ValueError('Source integrity failed; no analyses started and no files changed:\n'
                         + '\n'.join('- ' + item for item in problems)
                         + '\nRestore the approved v16 source/input files with their exact bytes. '
                         'Keep existing results, logs and checkpoints. Do not edit saved signatures '
                         'or regenerate the manifest to hide a mismatch.')
    return len(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    count = verify_sources(root)
    print(f'Verified v16 source integrity: {count} protected files; checkpoint registry matches. '
          'No analyses executed and no files changed.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc))
