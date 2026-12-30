"""Shared reproducibility settings for all experimental stages."""
import json
from pathlib import Path

SEEDS = (42, 123, 456)
DEFAULT_SEED = SEEDS[0]
GRID_SEARCH_SEED = DEFAULT_SEED
ANCHOR_REPEATS = 20


def repeated_seeds(n, primary=DEFAULT_SEED):
    """Use shared seeds first, then distinct deterministic extra seeds."""
    values = list(dict.fromkeys((primary, *SEEDS)))
    candidate = primary
    while len(values) < n:
        candidate = (candidate + 1) % (2**32)
        if candidate not in values:
            values.append(candidate)
    return tuple(values[:n])


def calibration_seed(results):
    """Honor the actual Step 5.0 seed, including explicit CLI overrides."""
    path = Path(results) / '10 - execution' / 'run_manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing calibration manifest: {path}. Run Step 5.0 first.')
    return int(json.loads(path.read_text(encoding='utf-8'))['parameters']['seed'])


def write_seed_manifest(out, **settings):
    path = Path(out) / '99 - execution metadata'
    path.mkdir(parents=True, exist_ok=True)
    (path / 'seed_manifest.json').write_text(json.dumps({'configured_seeds': SEEDS, **settings}, indent=2), encoding='utf-8')

# Step 3 scratch matrix settings
DISTANCE_BLOCK_SIZE = 512
MATRIX_MEMMAP_MIN_BYTES = 64 * 1024**2
