"""Bounded CPU workers and lossless fingerprint shards used only by Step 6.2.

Only the parent process writes caches. Workers receive the exact standard()/fp()
source from the calling script; scientific definitions are never duplicated here.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

CACHE_VERSION = 1
_standard = _fingerprint = None
_queries = ()
_query_keys = ()


def configure_worker(standard_source, fingerprint_source, query_keys=(), query_binary=()):
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'ARROW_NUM_THREADS'):
        os.environ[key] = '1'
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    namespace = dict(Chem=Chem, DataStructs=DataStructs, MACCSkeys=MACCSkeys,
                     MurckoScaffold=MurckoScaffold,
                     CHOOSER=rdMolStandardize.LargestFragmentChooser(preferOrganic=True),
                     UNCHARGER=rdMolStandardize.Uncharger(),
                     GEN=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048))
    exec(compile(standard_source+'\n'+fingerprint_source, '<step62 scientific functions>', 'exec'), namespace)
    global _standard, _fingerprint, _queries, _query_keys
    _standard, _fingerprint = namespace['standard'], namespace['fp']
    _queries = tuple(DataStructs.ExplicitBitVect(value) for value in query_binary)
    _query_keys = tuple(key.encode('ascii') for key in query_keys)


@contextmanager
def worker_pool(workers, standard_source, fingerprint_source, query_keys=(), query_binary=()):
    arguments = (standard_source, fingerprint_source, query_keys, query_binary)
    if workers == 1:
        configure_worker(*arguments)
        yield None
    else:
        # spawn works on Windows and avoids inheriting native RDKit/BLAS state.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=configure_worker, initargs=arguments) as pool:
            yield pool


def ordered_map(pool, function, tasks, window):
    """Submit at most window tasks, unlike unbounded Executor.map on Python 3.11."""
    from itertools import islice
    tasks = iter(tasks)
    while True:
        group = list(islice(tasks, max(1, window)))
        if not group:
            break
        if pool is None:
            yield from map(function, group)
        else:
            futures = [pool.submit(function, task) for task in group]
            for future in futures:
                yield future.result()


def standardize_chunk(smiles):
    return [_standard(value) for value in smiles]


def fingerprint_chunk(task):
    from rdkit import Chem
    name, smiles = task
    return [_fingerprint(Chem.MolFromSmiles(value), name).ToBinary() for value in smiles]


def scan_chunk(task):
    """Exact float64 RDKit Tanimoto, with full-InChIKey identity exclusion."""
    from rdkit import DataStructs
    keys, binaries, keep = task
    reference = [DataStructs.ExplicitBitVect(value) for value in binaries]
    keys = np.asarray(keys, dtype='S27')
    top = np.full((len(_queries), keep), -1., dtype=np.float64)
    for i, query in enumerate(_queries):
        values = np.asarray(DataStructs.BulkTanimotoSimilarity(query, reference))
        values[keys == _query_keys[i]] = -1.
        count = min(keep, len(values))
        if count:
            top[i, :count] = np.partition(values, len(values)-count)[-count:]
    return top


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class FingerprintCache:
    """Immutable RDKit binary shards, with a small atomic commit manifest.

    Serialization preserves the exact bit length (including MACCS's 167 bits).
    Shards use NumPy arrays without pickle. Each committed shard has a checksum.
    An interrupted, uncommitted shard is safely replaced on the next build.
    """
    def __init__(self, folder, identity, rows, chunk_rows):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder/'manifest.json'
        self.identity = identity
        self.total = rows
        if self.path.exists():
            self.meta = json.loads(self.path.read_text(encoding='utf-8'))
            if (self.meta.get('version') != CACHE_VERSION or self.meta.get('identity') != identity
                    or self.meta.get('total') != rows):
                raise ValueError(f'Fingerprint cache identity mismatch: {self.folder}')
        else:
            self.meta = dict(version=CACHE_VERSION, identity=identity, total=rows,
                             chunk_rows=chunk_rows, parts=0, rows=0, complete=False)
            atomic_json(self.path, self.meta)
        self.chunk_rows = int(self.meta['chunk_rows'])
        count = int(self.meta['rows'])
        parts = int(self.meta['parts'])
        if (self.chunk_rows < 1 or not 0 <= count <= rows or parts < 0
                or parts != (count+self.chunk_rows-1)//self.chunk_rows
                or (count < rows and count % self.chunk_rows)
                or self.meta['complete'] != (count == rows)):
            raise ValueError(f'Invalid fingerprint cache checkpoint: {self.folder}')

    def part_path(self, number):
        return self.folder/f'part_{number:08d}.npz'

    @staticmethod
    def digest(keys, offsets, payload):
        h = hashlib.sha256()
        for array in (keys, offsets, payload):
            h.update(array.tobytes())
        return h.hexdigest()

    def append(self, keys, binaries):
        if self.meta['complete']:
            raise ValueError('Cannot append to a complete fingerprint cache')
        start = int(self.meta['rows'])
        if len(keys) != min(self.chunk_rows, self.total-start) or len(binaries) != len(keys):
            raise ValueError('Invalid fingerprint shard row count')
        keys = np.asarray(keys, dtype='S27')
        offsets = np.zeros(len(binaries)+1, dtype='<i8')
        offsets[1:] = np.cumsum([len(value) for value in binaries])
        payload = np.frombuffer(b''.join(binaries), dtype=np.uint8)
        path = self.part_path(int(self.meta['parts']))
        temporary = path.with_name(path.name+'.tmp')
        with temporary.open('wb') as handle:
            np.savez(handle, keys=keys, offsets=offsets, payload=payload,
                     identity=np.array(self.identity), start=np.array(start),
                     checksum=np.array(self.digest(keys, offsets, payload)))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        self.meta = dict(self.meta, parts=int(self.meta['parts'])+1,
                         rows=start+len(keys), complete=start+len(keys)==self.total)
        atomic_json(self.path, self.meta)

    def read(self, number):
        with np.load(self.part_path(number), allow_pickle=False) as data:
            keys, offsets, payload = data['keys'], data['offsets'], data['payload']
            start = number*self.chunk_rows
            count = min(self.chunk_rows, self.total-start)
            if (str(data['identity']) != self.identity or int(data['start']) != start
                    or keys.dtype != np.dtype('S27') or keys.shape != (count,)
                    or offsets.dtype != np.dtype('<i8') or offsets.shape != (count+1,)
                    or payload.dtype != np.dtype('uint8') or payload.ndim != 1
                    or offsets[0] != 0 or offsets[-1] != len(payload)
                    or np.any(np.diff(offsets) <= 0)
                    or str(data['checksum']) != self.digest(keys, offsets, payload)):
                raise ValueError(f'Invalid fingerprint cache shard: {self.part_path(number)}')
            raw = payload.tobytes()
            binaries = [raw[int(left):int(right)] for left, right in zip(offsets[:-1], offsets[1:])]
            return keys, binaries

    def blocks(self, skip=0):
        if not self.meta['complete'] or not 0 <= skip <= self.total:
            raise ValueError('Incomplete fingerprint cache or invalid scan offset')
        number, offset = divmod(skip, self.chunk_rows)
        for i in range(number, int(self.meta['parts'])):
            keys, binaries = self.read(i)
            yield keys[offset:], binaries[offset:]
            offset = 0
