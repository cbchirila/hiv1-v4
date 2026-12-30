"""Keep the start-script interface while using the frozen v16 workflow."""
import argparse
import os
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


def python_in(folder):
    return ROOT / folder / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', nargs='?', default='0.0')
    parser.add_argument('backend', nargs='?', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--check-environments', action='store_true')
    parser.add_argument('--through-step', default='7')
    parser.add_argument('--analysis-python', default=os.environ.get('V16_ANALYSIS_PYTHON', str(python_in('env4'))))
    parser.add_argument('--patent-python', default=os.environ.get('V16_PATENT_PYTHON', str(python_in('env4_patent_v16'))))
    parser.add_argument('--patent-profile', choices=['analysis', 'patent-v16'], default='patent-v16')
    args = parser.parse_args(argv)
    forwarded = ['--from-step', args.first, '--through-step', args.through_step,
                 '--backend', args.backend, '--analysis-python', args.analysis_python,
                 '--patent-python', args.patent_python, '--patent-profile', args.patent_profile]
    if args.dry_run:
        forwarded.append('--dry-run')
    if args.check_environments:
        forwarded.append('--check-environments')
    driver = runpy.run_path(str(Path(__file__).with_name('run_v16.py')))
    return driver['main'](forwarded)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
