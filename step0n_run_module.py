"""Run modules with live progress, logs and same-machine completion receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import queue
import threading
import time
from step0l_checkpoint_signature import source_profiles

def stream_status(child, log, step, interval=30):
    """Show actual module output and a heartbeat for the last announced stage."""
    messages = queue.Queue()

    def read_output():
        try:
            for line in child.stdout:
                messages.put(('line', line))
        except Exception as exc:
            messages.put(('error', exc))
        finally:
            messages.put(('eof', None))

    def emit(message):
        print(message, flush=True)
        log.write(message + '\n')
        log.flush()

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    started = last_status = time.monotonic()
    operation = 'Starting scientific module and loading dependencies'
    phase = 'not yet announced'
    emit(f'[STATUS] Step {step} | operation: {operation}')
    eof = False
    while not (eof and child.poll() is not None):
        try:
            kind, value = messages.get(timeout=min(1, interval))
        except queue.Empty:
            kind, value = None, None
        if kind == 'line':
            log.write(value)
            log.flush()
            print(value, end='', flush=True)
            if value.startswith('[PROGRESS]'):
                fields = value.strip().split(' | ')
                phase = fields[1] if len(fields) > 1 else 'not yet announced'
                operation = fields[-1]
        elif kind == 'error':
            raise value
        elif kind == 'eof':
            eof = True
        now = time.monotonic()
        if now - last_status >= interval and child.poll() is None:
            seconds = int(now - started)
            elapsed = f'{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}'
            emit(f'[STATUS] Step {step} | RUNNING | {phase} | elapsed: {elapsed} | last announced operation: {operation}')
            last_status = now
    reader.join(timeout=1)
    return child.wait()

# Receipt migration for the immediately preceding display-only runner revision.
PREVIOUS_RUNNER_SHA256 = 'ea654fa47c8a84af31c87e4b59f2ebfc66245d4670c2c5f4a8ca7845c1cb86e3'

DEPENDENCIES = {
    '1': [], '2': ['1'], '3': ['1'], '4': ['1'], '5.0': ['1'],
    '5.1': ['1', '5.0'], '5.2': ['1', '5.0'], '5.3': ['1', '5.0'],
    '5.4': ['1'], '6.1': ['1'], '6.2': ['1', '5.0', '6.1'],
    '6.2g': ['1', '5.0', '6.1'], '7': ['1', '5.0', '6.2'],
}
RESUMABLE = {'3', '6.2', '6.2g'}


def snapshot(folder):
    return [(p.relative_to(folder).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(folder.rglob('*')) if p.is_file()]


def dependency_folders(root, step, script_args=()):
    folders = {s: root / f'results - step{s}' for s in DEPENDENCIES[step]}
    if step == '7':
        value = None
        for i, arg in enumerate(script_args):
            if arg == '--step62' and i + 1 < len(script_args):
                value = script_args[i + 1]
            elif arg.startswith('--step62='):
                value = arg.split('=', 1)[1]
        if value is not None:
            path = Path(value)
            folders['6.2'] = path if path.is_absolute() else root / path
    return folders


def fingerprint(root, step, runner_digest=None, profile=None, script_args=()):
    content = []
    files = set(root.glob('*.py')) | set(root.glob('*.smi'))
    files |= {root / 'CM_AIM.txt', root / 'step3_checkpoint_baseline.txt'}
    files |= set(root.glob('requirements*.txt'))
    for path in sorted(files):
        if not path.is_file():
            continue
        record = profile['files'][path.name] if profile and path.suffix == '.py' else None
        name = record['name'] if record else path.name
        digest = record['sha256'] if record else hashlib.sha256(path.read_bytes()).hexdigest()
        if path.name == 'step0n_run_module.py' and runner_digest:
            digest = runner_digest
        content.append((name, digest))
    # Keep only the former receipt marker for the removed, unused input.
    # No molecular data are loaded or reconstructed from this digest.
    if not (root / 'drugcentral.smi').exists():
        content.append(('drugcentral.smi', '92b54b4177c49a47abd2fdc5391192af23e1bc0cabb17ed9717df11c3f7dec19'))
    content.sort(key=lambda row: row[0].casefold())
    packages = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    external = []
    if step in {'6.1', '6.2', '6.2g'}:
        external = snapshot(root / 'surechembl')
        external += [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                     for p in sorted(root.glob('*')) if p.suffix in {'.parquet', '.h5'}]
    dependencies = {s: snapshot(path) for s, path in dependency_folders(root, step, script_args).items()}
    value = [platform.node(), str(root), sys.executable, sys.version,
             sorted(packages.splitlines()), content, dependencies, external]
    if script_args:
        value.append(list(script_args))
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def signature_matches(saved, root, step, signature, script_args):
    if saved == signature:
        return True
    if saved == fingerprint(root, step, PREVIOUS_RUNNER_SHA256, script_args=script_args):
        return True
    for profile in source_profiles(root):
        for previous in (None, PREVIOUS_RUNNER_SHA256):
            if saved == fingerprint(root, step, previous, profile, script_args):
                return True
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', required=True, type=Path)
    parser.add_argument('--resume-existing', action='store_true',
                        help='Allow checkpoint-aware Steps 3/6.2/6.2g to resume existing outputs')
    parser.add_argument('--plan', action='store_true', help='Print command without executing it or writing files')
    parser.add_argument('script', type=Path)
    parser.add_argument('script_args', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    script = args.script.resolve()
    root = script.parent
    step = script.name.split('_')[0][4:]
    if step not in DEPENDENCIES or not script.is_file():
        parser.error('Unknown or missing scientific step')
    command = [sys.executable, '-u', str(script), *args.script_args]
    if args.plan:
        print(json.dumps({'step': step, 'command': command,
                          'dependencies': {k: str(v) for k, v in dependency_folders(root, step, args.script_args).items()}}))
        return 0
    receipt = args.log.parent / f'completed - step{step}.json'
    output = root / f'results - step{step}'
    print(f'[STATUS] Step {step} | Checking completion and compatible source names', flush=True)
    signature = fingerprint(root, step, script_args=args.script_args)
    current_outputs = snapshot(output)
    if receipt.is_file():
        try:
            saved = json.loads(receipt.read_text(encoding='utf-8'))
            if (current_outputs and saved.get('outputs') == [list(row) for row in current_outputs]
                    and signature_matches(saved.get('signature'), root, step, signature, args.script_args)):
                print(f'[PROGRESS] Step {step} | SKIPPED: verified completion; inputs and outputs unchanged.', flush=True)
                return 0
        except (ValueError, OSError):
            pass
    if current_outputs and not (args.resume_existing and step in RESUMABLE):
        print(f'ERROR: Existing Step {step} outputs have no matching completion receipt. '
              'All files were preserved; no calculation was started. '
              'Verify the previous run before resubmitting this step.', flush=True)
        return 2
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open('a', encoding='utf-8') as log:
        log.write('\n--- New invocation; previous log preserved ---\n')
        with subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='backslashreplace', bufsize=1) as child:
            code = stream_status(child, log, step)
    if code:
        print(f'ERROR: {script.name} exited with code {code}. Progress and completion records were preserved.', flush=True)
        return code if code >= 0 else 1
    outputs = snapshot(output)
    if outputs:
        if receipt.is_file():
            import shutil
            shutil.copy2(receipt, receipt.with_name(receipt.name + f'.previous-{time.time_ns()}'))
        temporary = receipt.with_suffix('.tmp')
        temporary.write_text(json.dumps({'signature': signature, 'outputs': outputs,
                                         'script_args': args.script_args}, indent=2), encoding='utf-8')
        os.replace(temporary, receipt)
    print(f'[STATUS] Step {step} | COMPLETED', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
