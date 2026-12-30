#!/usr/bin/env python3
"""Exact, disk-backed patent-referenced DCNS. No similarity cutoff.
Input: complete SureChEMBL compounds parquet file(s), not patent hits.
CSV.GZ tables are saved after each fingerprint/k subexperiment.
Results are published after each completed fingerprint. During long reference
passes, progress.json and explicitly provisional scan previews are updated.
Outputs are grouped in analysis subfolders 01..10, with shared reference/cache
in 00 and execution status in 11. Existing flat/SQLite outputs are not migrated.
CPU workers precompute lossless fingerprint shards; PyCUDA scans them exactly; exact identity lookups are
cached, including negative matches. Scientific formulas and random draws are unchanged.aaa
"""
# HARTA CELOR 10 ANALIZE DIN STEP 6.2
# Numerele PAS 01..10 corespund subfolderelor analizelor; fisierele sunt numerotate local.
# Calculele si raportarea sunt in main(), scores(), effect() si publish_results().
# PAS 01 - P-DCNS Computation: scoruri pe molecule, fingerprint si k.
# PAS 02 - AIM-CM Comparison: efecte intre grupuri, bootstrap si teste la k=10.
# PAS 03 - DCNS vs. P-DCNS: comparatie cu Step 5.0, sapte formulari comune, k=10.
# PAS 04 - Component Contribution Analysis: schimbari medii pe componente.
# PAS 05 - Formulation Robustness: noua variante, componente si ablatii incluse.
# PAS 06 - Neighborhood Sensitivity: k=5,10,20,30, cu reper local recalculat.
# PAS 07 - Cross-Fingerprint Robustness: acord intre fingerprint-uri la k=10.
# PAS 08 - Calibration Anchor Sensitivity: subseturi imbricate de ancore.
# PAS 09 - Exact Match Sensitivity: includere/excludere potriviri InChIKey.
# PAS 10 - Indexed Coverage Comparison: optional, inventar Step 6.1 + ECFP4.
# Implicit se parcurg toate cele patru fingerprint-uri; --fingerprints restrange lista.

from step0l_checkpoint_signature import source_variants, select_fingerprint_identity
from step0d_result_layout import result_root
from step0c_pipeline_config import DEFAULT_SEED
import argparse, json, hashlib, zipfile, io, sys, shutil, time, os, subprocess, gc, gzip, csv, re
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
    os.environ[_var] = "1"
from pathlib import Path
from itertools import islice
from step0j_patent_reference_csv import CsvReference
from step0h_output_sequence import output_file, known_output, reserve_output, logical_output
from step0i_csv_groups import append_table
# Keep the supervisor lightweight: no RDKit, NumPy, Arrow or plotting imports.

REFERENCE_DIR = '00 - reference and cache'
ANALYSIS_DIRS = {
    1: '01 - P-DCNS computation',
    2: '02 - AIM-CM comparison',
    3: '03 - DCNS vs P-DCNS',
    4: '04 - component contribution',
    5: '05 - formulation robustness',
    6: '06 - neighborhood sensitivity',
    7: '07 - cross-fingerprint robustness',
    8: '08 - calibration anchor sensitivity',
    9: '09 - exact match sensitivity',
    10: '10 - indexed coverage comparison',
}
EXECUTION_DIR = '11 - execution'
OUTPUT_DIRS = (REFERENCE_DIR, *ANALYSIS_DIRS.values(), EXECUTION_DIR)


def result_directory(root, category):
    """Keep shared reference data, each analysis and execution status separate."""
    if category not in OUTPUT_DIRS:
        raise ValueError(f'Unknown Step 6.2 output category: {category}')
    folder = Path(root) / category
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def initialize_output_layout(root):
    for category in OUTPUT_DIRS:
        result_directory(root, category)


def result_file(root, category, name):
    """Number outputs independently inside their analysis subfolder."""
    if Path(name).name != name or '/' in name or '\\' in name:
        raise ValueError('Step 6.2 output names cannot contain directories')
    return output_file(result_directory(root, category), name)


def atomic_text(path, text):
    path=reserve_output(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='') as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


_incremental_out = None


PROGRESS_FIELDS = (
    'stage','status','updated_at','fingerprint','input_rows','input_rows_committed',
    'total_input_rows','valid_rows','invalid_rows','unique_rows','reference_rows_seen',
    'reference_rows_scanned','reference_rows_total','percent','parts_done','parts_total',
    'merge_rows_consumed','merge_rows_total','merge_rows_written','merge_job',
    'completed_fingerprints','requested_fingerprints','results_complete','extra_json')


def archive_status(record):
    if _incremental_out is None:
        return
    values={key:json.dumps(value) if isinstance(value,(list,dict)) else value
            for key,value in record.items()}
    values['extra_json']=json.dumps({key:value for key,value in record.items()
                                    if key not in PROGRESS_FIELDS})
    append_table(result_directory(_incremental_out, EXECUTION_DIR),'progress',PROGRESS_FIELDS,
                 [[values.get(field,'') for field in PROGRESS_FIELDS]])


def write_csv_file(frame, destination):
    destination=reserve_output(destination)
    tmp = destination.with_name(destination.name + '.tmp')
    opener = gzip.open if destination.name.endswith('.gz') else open
    options = {'compresslevel': 3} if destination.name.endswith('.gz') else {}
    with opener(tmp, 'wt', encoding='utf-8', newline='', **options) as handle:
        frame.to_csv(handle, index=False)
    # Close gzip first so the footer is committed as well.
    with open(tmp, 'r+b') as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, destination)


def table_rows(frame):
    return ([None if pd.isna(value) else value for value in row]
            for row in frame.itertuples(index=False,name=None))


def incremental_csv(frame,label):
    if _incremental_out is None:
        return
    families={
        '_top30':'retained_neighbors',
        '_query_scores':'query_scores',
        '_calibration_scores':'calibration_scores',
        '_calibration_parameters':'subexperiment_parameters',
        '_identity_policy':'subexperiment_identity_policy',
        '_AIM_CM_effects_raw':'subexperiment_effects',
        '_nested_anchor_sensitivity':'subexperiment_anchor_sensitivity',
        '_subexperiment_complete':'subexperiment_status',
    }
    family=next((family for suffix,family in families.items() if label.endswith(suffix)),None)
    if family is None:
        raise ValueError(f'Unknown incremental table type: {label}')
    category = {
        'retained_neighbors': ANALYSIS_DIRS[1],
        'query_scores': ANALYSIS_DIRS[1],
        'calibration_scores': ANALYSIS_DIRS[1],
        'subexperiment_parameters': ANALYSIS_DIRS[1],
        'subexperiment_identity_policy': ANALYSIS_DIRS[9],
        'subexperiment_effects': ANALYSIS_DIRS[2],
        'subexperiment_anchor_sensitivity': ANALYSIS_DIRS[8],
        'subexperiment_status': EXECUTION_DIR,
    }[family]
    append_table(result_directory(_incremental_out, category),family,tuple(frame.columns),table_rows(frame),
                 logical='snapshot_'+label)


def atomic_csv(frame,path):
    """One compressed table per result type; neighbor batches share one stream."""
    path=logical_output(path)
    if 'provisional_neighbors_' in path.name:
        fingerprint=str(frame.fingerprint.iloc[0]) if len(frame) else 'empty'
        scanned=int(frame.reference_rows_scanned.iloc[0]) if len(frame) else 0
        append_table(path.parent,'query_neighbors',tuple(frame.columns),table_rows(frame),
                     logical=f'neighbors_{fingerprint}_{scanned}',batch_id=scanned)
        return
    if not path.name.endswith('.csv.gz'):
        path=path.with_name(path.name+'.gz')
    write_csv_file(frame,path)


_progress_clock = {}


def progress(a, stage, force=False, **details):
    """Lightweight atomic status; also usable by the supervisor without RDKit."""
    now = time.monotonic()
    key = (str(a.out), stage)
    if not force and now - _progress_clock.get(key, float('-inf')) < a.publish_every:
        return False
    record = dict(status='complete' if stage == 'complete' else 'running', stage=stage,
                  updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  **details)
    atomic_text(result_file(a.out, EXECUTION_DIR, 'progress.json'),
                json.dumps(record, indent=2, allow_nan=False))
    archive_status(record)
    _progress_clock[key] = now
    return True


def failure_status(out, status, error):
    path = result_file(out, EXECUTION_DIR, 'progress.json')
    try:
        record = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        record = {}
    record.update(status=status, error=str(error),
                  updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    atomic_text(path, json.dumps(record, indent=2, allow_nan=False))

def supervise():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--out',type=Path,default=result_root("6.2g"))
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--worker-rows',type=int,default=100000)
    a,_=parser.parse_known_args()
    a.out = a.out.resolve()
    if a.batch<1 or a.worker_rows<1: parser.error('Invalid worker/batch size')
    initialize_output_layout(a.out)
    with open(reserve_output(result_file(a.out, EXECUTION_DIR, 'run.lock')),'a+b') as lock:
        inherited = {}
        if os.name == 'nt':
            import msvcrt
            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b'0')
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            inherited = {'pass_fds': (lock.fileno(),)}
        batch=a.batch; budget=a.worker_rows; failures=0
        while True:
            cmd=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--internal-worker','--batch',str(batch),'--worker-rows',str(budget)]
            try:
                rc=subprocess.run(cmd,**inherited).returncode
            except KeyboardInterrupt:
                failure_status(a.out, 'interrupted', 'Interrupted by user; checkpoints preserved')
                raise
            if rc==0: return
            if rc==75: failures=0; continue
            if rc in (-9,137) and failures<4:
                failures+=1; batch=max(1,batch//2); budget=max(batch,budget//2)
                print(f'Worker SIGKILL; retry from checkpoint: batch={batch}, worker_rows={budget}',flush=True); continue
            failure_status(a.out, 'failed', f'Worker exited with code {rc}; checkpoints preserved')
            raise SystemExit(f'Worker failed ({rc}); committed checkpoints preserved. Inspect logs before retrying.')

if __name__=='__main__' and '--internal-worker' not in sys.argv and not any(x in sys.argv for x in ('-h','--help','--gpu-self-test')):
    supervise(); sys.exit(0)

import inspect
import step0k_step62_cpu as cpu
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr, kendalltau, mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RDLogger.DisableLog('rdApp.*')
CHOOSER=rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
UNCHARGER=rdMolStandardize.Uncharger()
GEN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
FPS=['ECFP4','RDKit','MACCS','Morgan_counts']
KS=[5,10,20,30]
FORMS=['Original','Equal','Redundancy-aware','Geometric','D_NN','D_local','D_scaf','No_density','No_scaffold']
def standard(s):
    try:
        m=Chem.MolFromSmiles(str(s)); m=UNCHARGER.uncharge(CHOOSER.choose(m)); Chem.SanitizeMol(m)
        key=Chem.MolToInchiKey(m)
        if not key: return None
        return key,Chem.MolToSmiles(m),Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception: return None

def fp(m,n):
    if n=='ECFP4': return GEN.GetFingerprint(m)
    if n=='RDKit': return Chem.RDKFingerprint(m,fpSize=2048)
    if n=='MACCS': return MACCSkeys.GenMACCSKeys(m)
    v=DataStructs.ExplicitBitVect(16384)
    for i,c in GEN.GetCountFingerprint(m).GetNonzeroElements().items():
        for j in range(min(c,8)): v.SetBit(i*8+j)
    return v

def batches(paths,size,skip=0):
    import pyarrow.parquet as pq
    for p in paths:
        f=pq.ParquetFile(p, memory_map=False, pre_buffer=False)
        if 'smiles' not in f.schema_arrow.names: raise ValueError(f'Not a compound parquet: {p}')
        for rg in range(f.num_row_groups):
            count=f.metadata.row_group(rg).num_rows
            if skip>=count: skip-=count; continue
            for b in f.iter_batches(batch_size=size,row_groups=[rg],columns=['smiles'],use_threads=False):
                if skip>=b.num_rows: skip-=b.num_rows; continue
                if skip: b=b.slice(skip); skip=0
                yield b.column(0).to_pylist()
            gc.collect()
    if skip: raise RuntimeError('Checkpoint exceeds source length')

def recycle():
    print('Checkpoint committed; recycling worker to release native memory.',flush=True)
    raise SystemExit(75)

def disk_check(path, minimum):
    free=shutil.disk_usage(path).free
    if free < minimum*1024**3:
        raise RuntimeError(f'Low disk space: {free/1024**3:.2f} GiB free at {path}; free space and rerun to resume.')

def open_reference(out,a):
    folder=result_directory(out, REFERENCE_DIR)
    print('CSV.GZ reference:',folder,flush=True)
    return CsvReference(folder,chunk_rows=a.reference_chunk_rows,worker_rows=a.worker_rows,
                        on_progress=lambda stage,**details: progress(a,stage,**details),
                        on_recycle=recycle,disk_check=lambda: disk_check(out,a.min_free_gib))


def scientific_sources():
    return inspect.getsource(standard), inspect.getsource(fp)


def cpu_pool(a, rows=(), name=None):
    query_binary = [fp(Chem.MolFromSmiles(row[1]), name).ToBinary() for row in rows] if name else ()
    return cpu.worker_pool(a.cpu_workers, *scientific_sources(),
                           [row[0] for row in rows], query_binary)


def prepare(reference,paths,a):
    if reference.meta.get('complete') != 'yes' and reference.meta.get('stage', 'standardization') == 'standardization':
        # Feed the existing reference writer in its original order, including
        # original invalid SMILES. Only the standardization work is parallel.
        with cpu_pool(a) as pool:
            pending = iter(())
            def prepared_batches(skip):
                nonlocal pending
                for values in batches(paths, a.fp_chunk_rows, skip=skip):
                    tasks = [values[i:i+a.cpu_task_rows] for i in range(0, len(values), a.cpu_task_rows)]
                    results = cpu.ordered_map(pool, cpu.standardize_chunk, tasks, a.cpu_workers)
                    pending = (row for group in results for row in group)
                    yield values
            reference.prepare(paths, prepared_batches, lambda value: next(pending),
                              rdBase.rdkitVersion, a.expected_rows)
    else:
        reference.prepare(paths,lambda skip: batches(paths,a.batch,skip=skip),
                          standard,rdBase.rdkitVersion,a.expected_rows)
    if a.check_reference:
        reference.validate()
    progress(a,'standardization',force=True,input_rows=int(reference.meta['input']),
             total_input_rows=a.expected_rows,unique_rows=reference.unique,
             invalid_rows=int(reference.meta['invalid']),complete=True)


def cpu_cache_signatures(reference):
    # Only verified source-name revisions share caches; all data/version keys remain.
    values = []
    for source in source_variants(Path(__file__)):
        for worker in source_variants(Path(cpu.__file__)):
            value = cpu.signature(dict(reference=dict(reference.meta), rdkit=rdBase.rdkitVersion,
                script=hashlib.sha256(source).hexdigest(),
                worker=hashlib.sha256(worker).hexdigest()))
            if value not in values:
                values.append(value)
    return values


def cpu_cache_signature(reference):
    return cpu_cache_signatures(reference)[0]


def exact_identity_lookup(reference, rows, out):
    keys = [row[0] for row in rows]
    identities = [cpu.signature([value, keys]) for value in cpu_cache_signatures(reference)]
    identity = identities[0]
    path = result_file(out, REFERENCE_DIR, f'exact_identity_lookup_{identity}.json')
    for candidate in identities:
        existing = result_file(out, REFERENCE_DIR, f'exact_identity_lookup_{candidate}.json')
        if existing.exists():
            identity, path = candidate, existing
            break
    if path.exists():
        record = json.loads(path.read_text(encoding='utf-8'))
        found = record.get('matches')
        if (record.get('identity') != identity or record.get('keys') != keys
                or record.get('complete') is not True or not isinstance(found, dict)
                or not set(found).issubset(keys)
                or any(not isinstance(value, str) or not value for value in found.values())
                or record.get('checksum') != cpu.signature(found)):
            raise ValueError(f'Invalid exact identity cache: {path}')
        return found
    found = reference.find_queries(keys)
    atomic_text(path, json.dumps(dict(identity=identity, keys=keys, matches=found,
        complete=True, checksum=cpu.signature(found)), sort_keys=True))
    return found


def precompute_fingerprints(reference, name, a, pool):
    identities = [cpu.signature([value, name]) for value in cpu_cache_signatures(reference)]
    cache_root = result_directory(a.out, REFERENCE_DIR) / 'cpu_fingerprints'
    identity = select_fingerprint_identity(identities, cache_root, name, reference.unique)
    folder = cache_root / identity / name
    cache = cpu.FingerprintCache(folder, identity, reference.unique, a.fp_chunk_rows)
    if cache.meta['complete']:
        return cache
    start = int(cache.meta['rows'])
    cursor = reference.numbered_rows(skip=start)
    progress(a, 'fingerprint_precomputation', force=True, fingerprint=name,
             reference_rows_scanned=start, reference_rows_total=reference.unique)
    try:
        while True:
            block = list(islice(cursor, cache.chunk_rows))
            if not block:
                break
            disk_check(a.out, a.min_free_gib)
            smiles = [row[2] for row in block]
            tasks = [(name, smiles[i:i+a.cpu_task_rows]) for i in range(0, len(smiles), a.cpu_task_rows)]
            groups = cpu.ordered_map(pool, cpu.fingerprint_chunk, tasks, a.cpu_workers)
            binaries = [value for group in groups for value in group]
            cache.append([row[1] for row in block], binaries)
            done = int(cache.meta['rows'])
            progress(a, 'fingerprint_precomputation', fingerprint=name,
                     reference_rows_scanned=done, reference_rows_total=reference.unique)
            if done-start >= a.worker_rows and not cache.meta['complete']:
                recycle()
    finally:
        cursor.close()
    if not cache.meta['complete']:
        raise RuntimeError('Fingerprint precomputation count mismatch')
    return cache


def query_data(path):
    if path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as archive:
            members=[name for name in archive.namelist()
                     if Path(name).name=='analysis_dataset_from_step1.csv']
            if len(members)!=1:
                raise ValueError('Expected exactly one analysis_dataset_from_step1.csv in the ZIP')
            with archive.open(members[0]) as member:
                d=pd.read_csv(member,dtype={'id':str})
    else:
        d=pd.read_csv(path,dtype={'id':str})
    d=d[d['set'].str.lower()=='literature'].copy()
    if set(d.group) != {'CM', 'AIM'} or d.inchikey.isna().any() or d.inchikey.duplicated().any():
        raise ValueError('Expected unique literature InChIKeys and both CM and AIM groups')
    rows=[standard(s) for s in d.smiles]
    if any(r is None for r in rows) or any(r[0]!=k for r,k in zip(rows,d.inchikey)): raise ValueError('Query standardization mismatch')
    return d.reset_index(drop=True),rows

def sample(reference,n,seed,a=None):
    # Uniform reservoir sampling in stable first-occurrence reference order.
    rng=np.random.default_rng(seed); out=[]
    for i,r in enumerate(reference.rows()):
        if a is not None and i % 100000 == 0:
            progress(a, 'calibration_sampling', reference_rows_seen=i)
        if i<n: out.append(r)
        else:
            j=int(rng.integers(i+1))
            if j<n: out[j]=r
    return out

def scaffold_absence(reference,rows,out,signature,a=None):
    path=result_file(out, REFERENCE_DIR, f'scaffold_absence_{signature[:20]}.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as z: return z['absent']
    wanted={}
    for i,(key,sm,sc) in enumerate(rows):
        if sc: wanted.setdefault(sc,[]).append((i,key))
    absent=np.array([float(bool(r[2])) for r in rows])
    for seen,(key,smiles,sc) in enumerate(reference.rows(),1):
        if a is not None and seen%100000==0:
            progress(a,'scaffold_membership',reference_rows_seen=seen,
                     unresolved_scaffolds=len(wanted))
        if sc not in wanted: continue
        remaining=[]
        for i,qkey in wanted[sc]:
            if key!=qkey: absent[i]=0.
            else: remaining.append((i,qkey))
        if remaining: wanted[sc]=remaining
        else: del wanted[sc]
        if not wanted: break
    atomic_npz(path,absent=absent)
    return absent

def atomic_npz(path,**data):
    path=reserve_output(path)
    tmp=path.with_suffix('.tmp.npz')
    with open(tmp,'wb') as f:
        np.savez(f,**data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def scan_preview(a, rows, name, top, done, total, force=False):
    """Observed neighbours of an incomplete reference are NOT final P-DCNS."""
    if not progress(a, 'fingerprint_scan', force=force, fingerprint=name,
                    reference_rows_scanned=done, reference_rows_total=total,
                    percent=100.0*done/total if total else 0.0,
                    preview_is_provisional=True):
        return
    observed = np.sort(top[:a.query_n], axis=1)[:, ::-1]
    records = []
    for row, values in zip(rows[:a.query_n], observed):
        valid = values[values >= 0]
        records.append(dict(inchikey=row[0], fingerprint=name,
                            reference_rows_scanned=done, reference_rows_total=total,
                            scan_complete=done == total, provisional=True,
                            eligible_neighbors_retained=len(valid),
                            observed_S_NN=float(valid[0]) if len(valid) else None,
                            observed_Slocal_k10=float(valid[:10].mean()) if len(valid) >= 10 else None))
    atomic_csv(pd.DataFrame(records), result_file(a.out, ANALYSIS_DIRS[1],
                                                f'provisional_neighbors_{name}.csv'))
    neighbors = np.sort(top, axis=1)[:, ::-1]
    retained = pd.DataFrame(np.where(neighbors>=0, neighbors, np.nan),
                            columns=[f'Tc_{j:02d}' for j in range(1, neighbors.shape[1]+1)])
    retained.insert(0, 'inchikey', [row[0] for row in rows])
    retained.insert(1, 'role', ['query']*a.query_n+['calibration']*(len(rows)-a.query_n))
    retained['fingerprint'] = name
    retained['reference_rows_scanned'] = done
    retained['reference_rows_total'] = total
    retained['provisional'] = True
    incremental_csv(retained, f'{name}_rows_{done:012d}_top30')

# CUDA scans preserve the RDKit fingerprint definitions and double-precision Tc.
# Each block ranks 128 reference molecules for one query and returns its top 30.
# The host merges those partial top lists exactly; no similarity matrix is stored.
CUDA_TILE = 128
CUDA_SOURCE = r'''
#define TILE 128
#define KEEP 30
extern "C" __global__ void tile_top(
    const unsigned int *q, const unsigned int *r,
    const int *qids, const int *rids,
    const int *qpop, const int *rpop,
    int nr, int nw, double *out)
{
    const int t = threadIdx.x;
    const int ri = blockIdx.x * TILE + t;
    const int qi = blockIdx.y;
    __shared__ double s[TILE];
    double v = -1.0;
    if (ri < nr && qids[qi] != rids[ri]) {
        int inter = 0;
        for (int w=0; w<nw; ++w)
            inter += __popc(q[qi*nw+w] & r[w*nr+ri]);
        int uni = qpop[qi] + rpop[ri] - inter;
        // Match RDKit: Tanimoto(empty, empty) is 0, not 1.
        v = uni ? (double)inter / (double)uni : 0.0;
    }
    s[t] = v;
    __syncthreads();
    // Descending bitonic sort; every compare/swap pair has one writer.
    for (int k=2; k<=TILE; k<<=1) {
        for (int j=k>>1; j>0; j>>=1) {
            int partner=t^j;
            if (partner>t) {
                double x=s[t], y=s[partner];
                bool descending=(t&k)==0;
                if ((descending && x<y) || (!descending && x>y)) {
                    s[t]=y; s[partner]=x;
                }
            }
            __syncthreads();
        }
    }
    if (t<KEEP)
        out[((size_t)qi*gridDim.x+blockIdx.x)*KEEP+t]=s[t];
}
'''


def packed_fps(fps):
    """RDKit binary encoding padded to 32-bit words; padding bits are zero."""
    if not fps: raise ValueError('Empty fingerprint batch')
    nbits=fps[0].GetNumBits(); width=((nbits+31)//32)*4
    data=np.zeros((len(fps),width),dtype=np.uint8)
    pop=np.empty(len(fps),dtype=np.int32)
    for i,f in enumerate(fps):
        if f.GetNumBits()!=nbits: raise ValueError('Mixed fingerprint dimensions')
        b=np.frombuffer(DataStructs.BitVectToBinaryText(f),dtype=np.uint8)
        data[i,:len(b)]=b; pop[i]=f.GetNumOnBits()
    return np.ascontiguousarray(data.view('<u4'),dtype=np.uint32),pop


class CudaTop:
    def __init__(self,qfps,qkeys,device):
        try:
            import pycuda.driver as cuda
            from pycuda.compiler import SourceModule
        except ImportError as exc:
            raise RuntimeError('Install PyCUDA and the NVIDIA CUDA Toolkit; nvcc must be on PATH.') from exc
        if max(KS)!=30: raise ValueError('CUDA KEEP must match max(KS)')
        cuda.init(); self.cuda=cuda; self.ctx=None; self.buffers=[]
        self.key_ids={key:i+1 for i,key in enumerate(dict.fromkeys(qkeys))}
        self.nq=len(qfps)
        if not 0<self.nq<=65535: raise ValueError('CUDA query count outside grid.y range')
        try:
            dev=cuda.Device(device); self.ctx=dev.make_context()
            self.module=SourceModule(CUDA_SOURCE,options=['--prec-div=true'],no_extern_c=True)
            self.kernel=self.module.get_function('tile_top')
            q,pop=packed_fps(qfps); self.nw=q.shape[1]
            self.q=self.upload(q); self.qpop=self.upload(pop)
            self.qids=self.upload(np.asarray([self.key_ids[k] for k in qkeys],dtype=np.int32))
            print('CUDA device:',dev.name(),flush=True)
        except BaseException:
            self.close(); raise

    def upload(self,array):
        ptr=self.cuda.mem_alloc(array.nbytes); self.buffers.append(ptr)
        self.cuda.memcpy_htod(ptr,array); return ptr

    def batch_top(self,rf,rkeys):
        r,pop=packed_fps(rf); nr=len(rf)
        if r.shape[1]!=self.nw: raise ValueError('Fingerprint width mismatch')
        tiles=(nr+CUDA_TILE-1)//CUDA_TILE
        ids=np.asarray([self.key_ids.get(k,0) for k in rkeys],dtype=np.int32)
        # Transpose so adjacent GPU threads read adjacent reference words.
        start=len(self.buffers)
        try:
            dr=self.upload(np.ascontiguousarray(r.T)); di=self.upload(ids); dp=self.upload(pop)
            host=np.empty((self.nq,tiles*max(KS)),dtype=np.float64)
            dout=self.cuda.mem_alloc(host.nbytes); self.buffers.append(dout)
            self.kernel(self.q,dr,self.qids,di,self.qpop,dp,np.int32(nr),np.int32(self.nw),dout,
                        block=(CUDA_TILE,1,1),grid=(tiles,self.nq,1))
            self.cuda.memcpy_dtoh(host,dout)
            return np.partition(host,-max(KS),axis=1)[:,-max(KS):]
        finally:
            for ptr in reversed(self.buffers[start:]): ptr.free()
            del self.buffers[start:]

    def close(self):
        if self.ctx is None: return
        try:
            for ptr in reversed(self.buffers): ptr.free()
            self.buffers.clear()
            self.kernel=None; self.module=None
        finally:
            self.ctx.pop(); self.ctx.detach(); self.ctx=None


def gpu_self_test(device):
    """Compare all four GPU fingerprint paths with exact RDKit CPU results."""
    smiles=['CCO','CCN','c1ccccc1','CC(=O)O','C','[He]','CCCl','CCCC','c1ccncc1']
    mols=[Chem.MolFromSmiles(x) for x in smiles]
    keys=[str(i) for i in range(len(mols))]
    for name in FPS:
        q=[fp(m,name) for m in mols]
        r=[q[i%len(q)] for i in range(263)]
        rk=[keys[i%len(q)] if i%3==0 else 'ref-'+str(i) for i in range(len(r))]
        # Exercise partial tiles, identity exclusion, and empty-fingerprint policy.
        q.append(DataStructs.ExplicitBitVect(q[0].GetNumBits())); qk=keys+['empty']
        r.append(DataStructs.ExplicitBitVect(q[0].GetNumBits())); rk.append('other-empty')
        expected=[]
        for f,key in zip(q,qk):
            v=np.asarray(DataStructs.BulkTanimotoSimilarity(f,r),dtype=np.float64)
            v[np.asarray(rk)==key]=-1.; expected.append(np.sort(v)[-30:][::-1])
        gpu=CudaTop(q,qk,device)
        try:
            actual=np.full((len(q),30),-1.)
            for start in range(0,len(r),131):
                part=gpu.batch_top(r[start:start+131],rk[start:start+131])
                actual=np.partition(np.concatenate((actual,part),axis=1),-30,axis=1)[:,-30:]
            np.testing.assert_allclose(np.sort(actual,axis=1)[:,::-1],expected,rtol=0,atol=1e-15)
        finally: gpu.close()
        print(name,': GPU top-30 equals RDKit CPU',flush=True)



def scan(reference,rows,name,batch,checkpoint,a):
    checkpoint=known_output(checkpoint)
    top=np.full((len(rows),max(KS)),-1.,dtype=np.float64); done=last=0
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as z:
            top=z['top']; done=int(z['done']); last=int(z['last'])
        if (top.shape!=(len(rows),max(KS)) or not np.isfinite(top).all()
                or not 0<=done<=reference.unique or last!=done):
            raise ValueError('Invalid scan checkpoint')
    print(name,'resuming at',done,flush=True)
    scan_preview(a,rows,name,top,done,reference.unique,force=True)
    start=done; blocks=0
    if done < reference.unique:
        # Keep the existing lossless CPU fingerprint cache and parallel generation.
        with cpu_pool(a) as pool:
            cache=precompute_fingerprints(reference,name,a,pool)
        qfps=[fp(Chem.MolFromSmiles(row[1]),name) for row in rows]
        gpu=CudaTop(qfps,[row[0] for row in rows],a.gpu_device)
        try:
            for keys,binaries in cache.blocks(skip=done):
                # Decode the exact RDKit binary representation, not a new fingerprint.
                for offset in range(0,len(keys),a.gpu_batch):
                    rkeys=keys[offset:offset+a.gpu_batch]
                    rf=[DataStructs.ExplicitBitVect(bytes(v)) for v in binaries[offset:offset+a.gpu_batch]]
                    local_top=gpu.batch_top(rf,rkeys)
                    top=np.partition(np.concatenate((top,local_top),axis=1),-max(KS),axis=1)[:,-max(KS):].copy()
                    done+=len(rkeys); last=done; blocks+=1
                    if blocks%a.checkpoint_every==0:
                        disk_check(a.out,a.min_free_gib)
                        atomic_npz(checkpoint,top=top,done=done,last=last)
                        scan_preview(a,rows,name,top,done,reference.unique)
                    print(name,'CUDA scanned',done,flush=True)
                    if done-start>=a.worker_rows:
                        atomic_npz(checkpoint,top=top,done=done,last=last)
                        scan_preview(a,rows,name,top,done,reference.unique,force=True)
                        recycle()
        finally:
            gpu.close()
    if done!=reference.unique:
        raise RuntimeError('Scan count mismatch')
    atomic_npz(checkpoint,top=top,done=done,last=last)
    scan_preview(a,rows,name,top,done,reference.unique,force=True)
    return np.sort(top,axis=1)[:,::-1]


def midcdf(v,r):
    s=np.sort(r);return (.5+.5*(np.searchsorted(s,v,'left')+np.searchsorted(s,v,'right')))/(len(s)+1)

# PAS 01 - P-DCNS Computation: componente brute D_NN, D_local, D_scaf.
# Reperul local este mediana mediilor top-k pentru ancorele de calibrare.
# PAS 05 - Formulation Robustness: aici sunt calculate cele noua variante.
# "Original" foloseste media celor trei componente brute (ponderi 1/3 fiecare).
# Variantele Equal/Redundancy-aware/Geometric folosesc componente calibrate ECDF.
def scores(top,absent,n,k):
    if np.any(top[:,k-1]<0): raise ValueError('Insufficient eligible reference molecules')
    nn=top[:,0]; loc=top[:,:k].mean(1); base=max(float(np.median(loc[n:])),1e-6)
    raw=np.column_stack([1-nn,np.clip(1-loc/base,0,1),absent]); z=np.column_stack([midcdf(raw[:,j],raw[n:,j]) for j in range(3)])
    corr=pd.DataFrame(z[n:]).corr(method='spearman').fillna(0).to_numpy(copy=True); np.fill_diagonal(corr,1)
    w=1/np.abs(corr).sum(1); w/=w.sum()
    f={'Original':raw.mean(axis=1),'Equal':z.mean(1),'Redundancy-aware':z@w,'Geometric':np.exp(np.log(np.maximum(z,1e-8)).mean(1)), 'D_NN':raw[:,0],'D_local':raw[:,1],'D_scaf':raw[:,2], 'No_density':raw[:,[0,2]].mean(axis=1),'No_scaffold':raw[:,:2].mean(axis=1)}
    return f,base,w,nn,loc

def agreement(x,y):
    # Include all ties at top-decile boundary (unlike arbitrary tie breaking).
    k=max(1,int(np.ceil(len(x)*.1))); A=set(np.flatnonzero(x>=np.sort(x)[-k])); B=set(np.flatnonzero(y>=np.sort(y)[-k]));return dict(rho=spearmanr(x,y).statistic,tau=kendalltau(x,y).statistic,jaccard=len(A&B)/len(A|B),top_n_a=len(A),top_n_b=len(B))

# PAS 02 - AIM-CM Comparison: x=AIM, y=CM; mediane, diferenta, Cliff delta,
# Mann-Whitney si interval bootstrap percentil 95% pe diferenta medianelor.
def effect(x,y,rng,b):
    u=mannwhitneyu(x,y,alternative='two-sided'); delta=2*u.statistic/(len(x)*len(y))-1
    bs=np.array([np.median(rng.choice(x,len(x)))-np.median(rng.choice(y,len(y))) for _ in range(b)])
    return dict(AIM_median=np.median(x),CM_median=np.median(y),median_difference=np.median(x)-np.median(y),cliff_delta=delta,p=u.pvalue,CI_low=np.quantile(bs,.025),CI_high=np.quantile(bs,.975))

def savefig(fig,out,name,category):
    try:
        fig.tight_layout()
        for suffix in ('png', 'pdf'):
            path = reserve_output(result_file(out, category, name+'.'+suffix))
            tmp = path.with_name(path.stem+'.tmp.'+suffix)
            fig.savefig(tmp, dpi=300)
            os.replace(tmp, path)
    finally:
        plt.close(fig)

# PAS 03 - DCNS vs. P-DCNS: incarcarea si validarea scorurilor conventionale.
# Sunt acceptate numai cele sapte formulari comune, pe aceleasi molecule/grupuri.
def load_step5(path, d, fingerprints):
    if path.is_file() and path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            matches=[x for x in z.namelist() if x.endswith('08 - novelty extensions/02_all_literature_scores_long.csv')]
            if len(matches)!=1: raise ValueError('Expected exactly one Step5 scores CSV in ZIP')
            old=pd.read_csv(z.open(matches[0]))
    else: old=pd.read_csv(path/'08 - novelty extensions/02_all_literature_scores_long.csv' if path.is_dir() else path)
    common=FORMS[:7]
    old=old[old.fingerprint.isin(fingerprints)&old.formula.isin(common)].copy()
    expected={(key,group,f,form) for key,group in zip(d.inchikey,d.group) for f in fingerprints for form in common}
    cols=['inchikey','group','fingerprint','formula']
    if old.duplicated(cols).any() or set(old[cols].itertuples(index=False,name=None))!=expected or not np.isfinite(old.score).all():
        raise ValueError('Step5 scores mismatch: expected all literature compounds for each of seven shared formulations and selected fingerprints')
    check = old.pivot(index=['inchikey','group','fingerprint'], columns='formula', values='score')
    if not np.allclose(check['Original'], check[['D_NN','D_local','D_scaf']].mean(axis=1),
                       atol=1e-10, rtol=0):
        raise ValueError('Step 5 input does not contain equal-weight primary DCNS. Use the regenerated results - step5.0.')
    return old

def save_subexperiment(a, name, k, d, cal, f, nn, loc, absent, nr,
                       allrows, params, effects, policy, anchor_checks):
    """Save all calculated tables for one completed fingerprint/k combination."""
    label = f'{name}_k{k:02d}'
    n = len(d)
    matches = lambda records: [r for r in records if r['fingerprint']==name and r.get('k', k)==k]
    # PAS 01 + PAS 05 + PAS 06 - salvarea imediata a scorurilor subexperimentului
    # curent (un fingerprint, un k, toate formularile), in CSV.GZ grupat pe tip.
    incremental_csv(pd.DataFrame(matches(allrows)), label+'_query_scores')
    anchors = []
    for form, values in f.items():
        for j, (key, smiles, scaffold) in enumerate(cal):
            i = n+j
            anchors.append(dict(inchikey=key, smiles=smiles, scaffold=scaffold,
                                fingerprint=name, k=k, formula=form, score=values[i],
                                S_NN=nn[i], Slocal=loc[i], scaffold_absent=absent[i]))
    incremental_csv(pd.DataFrame(anchors), label+'_calibration_scores')
    incremental_csv(pd.DataFrame(matches(params)), label+'_calibration_parameters')
    columns = ['id','inchikey','group','fingerprint','k','exact_Tc','baseline',
               'excluding_match','retaining_match','delta']
    # PAS 09 - rezultate intermediare ale politicii pentru molecule identice.
    incremental_csv(pd.DataFrame(matches(policy), columns=columns), label+'_identity_policy')
    if k==10:
        contrasts = pd.DataFrame(matches(effects))
        # Raw contrasts are available now. Holm needs the complete requested family.
        contrasts['p_Holm'] = np.nan
        contrasts['holm_family_complete'] = False
        # PAS 02 - contraste brute intermediare; Holm final apare dupa toate FP.
        incremental_csv(contrasts, label+'_AIM_CM_effects_raw')
        # PAS 08 - sensibilitatea la numarul ancorelor, pentru fingerprint-ul curent.
        incremental_csv(pd.DataFrame(matches(anchor_checks)), label+'_nested_anchor_sensitivity')
    metadata = dict(status='complete', scope='one fingerprint and k',
                    fingerprint=name, k=k, reference_unique=nr, query_n=n,
                    calibration_n=len(cal), bootstrap=a.boot, seed=a.seed,
                    holm_adjustment='See 02 - AIM-CM comparison after all requested fingerprints finish',
                    updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    incremental_csv(pd.DataFrame([metadata]), label+'_subexperiment_complete')
    print(f'Saved subexperiment: {name}, k={k} (CSV.GZ)',flush=True)


def publish_results(a, reference, d, cal, nr, old, coverage, allrows, params,
                    effects, policy, anchor_checks, completed):
    """Republish coherent tables/figures from fully scanned fingerprints only.

    Each file is replaced atomically. manifest.json is written last and records
    coverage; the set of files is not a single filesystem transaction. Holm
    adjustments stay empty until the entire requested family is available.
    """
    out = a.out
    n = len(d)
    complete = completed == a.fingerprints
    progress(a, 'publishing', force=True, completed_fingerprints=list(completed),
             requested_fingerprints=a.fingerprints)
    # PAS 01 - tabel cumulativ de scoruri pentru fingerprint-urile deja terminate.
    atomic_csv(pd.DataFrame(allrows), result_file(out, ANALYSIS_DIRS[1],
                                                 'pdcns_scores_long.csv'))
    # PAS 09 - tabel cumulativ excluding_match / retaining_match / delta.
    atomic_csv(pd.DataFrame(policy, columns=['id', 'inchikey', 'group', 'fingerprint', 'k', 'exact_Tc', 'baseline', 'excluding_match', 'retaining_match', 'delta']), result_file(out, ANALYSIS_DIRS[9], 'R22_patent_identity_policy.csv'))
    # PAS 08 - tabel cumulativ al sensibilitatii la subseturile de ancore.
    atomic_csv(pd.DataFrame(anchor_checks), result_file(out, ANALYSIS_DIRS[8], 'R46_nested_anchor_sensitivity.csv'))
    atomic_csv(pd.DataFrame([dict(analysis='P-DCNS full-library scan', n_reference=nr, n_anchors=len(cal), k=str(KS), variable='same full library for all queries and anchors'), dict(analysis='Nested reference coverage (historical S32)', n_reference=nr, n_anchors=len(cal), k='10', variable='not recomputed by this workflow; do not reuse historical weighted scores as Eq. (4)'), dict(analysis='Nested anchor sensitivity', n_reference=nr, n_anchors=len(cal), k='10', variable='anchor subset size; one nested sequence; fixed library'), dict(analysis='Neighborhood sensitivity', n_reference=nr, n_anchors=len(cal), k=str(KS), variable='k; baseline recalibrated'), dict(analysis='AIM-CM contrasts', n_reference=nr, n_anchors=len(cal), k='10', variable=f'Holm across {len(a.fingerprints) * len(FORMS)} fingerprint/formulation contrasts in AIM_CM_effects.csv and across {len(a.fingerprints)} Eq. (4) contrasts in AIM_CM_effects_Eq4.csv')]), result_file(out, EXECUTION_DIR, 'R46_experiment_inventory.csv'))
    s=pd.DataFrame(allrows);e=pd.DataFrame(effects);from statsmodels.stats.multitest import multipletests
    # PAS 02 - raportare pe toate formularile la k=10; Holm este complet numai
    # cand toate fingerprint-urile cerute au fost procesate.
    e['p_Holm']=multipletests(e.p,method='holm')[1] if complete else np.nan;e['holm_family_complete']=complete;atomic_csv(e, result_file(out, ANALYSIS_DIRS[2], 'AIM_CM_effects.csv'));atomic_csv(pd.DataFrame(params), result_file(out, ANALYSIS_DIRS[1], 'calibration_parameters.csv'))
    # PAS 02 - familie Holm separata pentru scorul principal Original / Eq. (4).
    primary_effects=e[e.formula=='Original'].copy()
    primary_effects['p_Holm']=multipletests(primary_effects.p,method='holm')[1] if complete else np.nan
    atomic_csv(primary_effects, result_file(out, ANALYSIS_DIRS[2], 'AIM_CM_effects_Eq4.csv'))
    # PAS 05 + PAS 06 - referinta de clasament: Original la k=10, pentru fiecare FP.
    # Se compara fiecare pereche (k, formula) cu aceasta referinta: rho, tau si
    # Jaccard top-decila. Pentru formulare izolata se citesc randurile k=10;
    # pentru vecinatate izolata se citesc randurile formula=Original.
    base=s[(s.k==10)&(s.formula=='Original')]; ag=[]
    for name in completed:
        x=base[base.fingerprint==name].score.to_numpy()
        for (k,form),g in s[s.fingerprint==name].groupby(['k','formula']): ag.append(dict(fingerprint=name,k=k,formula=form,**agreement(x,g.score.to_numpy())))
    robustness = pd.DataFrame(ag)
    atomic_csv(robustness.loc[robustness.k.eq(10)].copy(),
               result_file(out, ANALYSIS_DIRS[5], 'formulation_robustness.csv'))
    atomic_csv(robustness.loc[robustness.formula.eq('Original')].copy(),
               result_file(out, ANALYSIS_DIRS[6], 'neighborhood_sensitivity.csv'))
    # Preserve the full factorial table, including joint formulation/k changes.
    atomic_csv(robustness, result_file(out, ANALYSIS_DIRS[6], 'formulation_and_k_robustness.csv'))
    # PAS 07 - Cross-Fingerprint Robustness: perechi de FP, aceeasi formulare,
    # k=10. Tabelul se completeaza pe masura ce se termina fingerprint-urile.
    cross=[]
    for form in FORMS:
        for name in completed:
            for other in completed:
                x=s[(s.k==10)&(s.formula==form)&(s.fingerprint==name)].score.to_numpy();y=s[(s.k==10)&(s.formula==form)&(s.fingerprint==other)].score.to_numpy();cross.append(dict(formula=form,fingerprint=name,other=other,**agreement(x,y)))
    atomic_csv(pd.DataFrame(cross), result_file(out, ANALYSIS_DIRS[7], 'cross_fingerprint_robustness.csv'))
    # PAS 03 - DCNS vs. P-DCNS: asociere unu-la-unu cu Step 5.0 pe identitate,
    # grup, fingerprint si formulare; analiza este la k=10.
    shared=s[(s.k==10)&s.formula.isin(FORMS[:7])]
    m=shared.merge(old,on=['inchikey','group','fingerprint','formula'],suffixes=('_patent','_conventional'),validate='one_to_one')
    if len(m)!=len(shared): raise ValueError('Incomplete Step5 match')
    # PAS 03 - diferenta pe molecula are sensul P-DCNS minus DCNS.
    m['delta_PDCNS_minus_DCNS']=m.score_patent-m.score_conventional
    primary=m[m.formula=='Original'].copy()
    atomic_csv(primary, result_file(out, ANALYSIS_DIRS[3], 'DCNS_vs_PDCNS_Eq4.csv'))
    summaries=[]
    # PAS 04 - colectarea contributiilor; calculul este in bucla componentelor.
    contributions=[]
    for name,g in primary.groupby('fingerprint'):
        diff=g.delta_PDCNS_minus_DCNS
        summaries.append(dict(fingerprint=name,n=len(g),n_lower=int((diff < -1e-12).sum()),
            n_equal=int((diff.abs() <= 1e-12).sum()),n_higher=int((diff > 1e-12).sum()),
            median_paired_difference=diff.median(),
            **agreement(g.score_conventional.to_numpy(),g.score_patent.to_numpy())))
        # PAS 04 - Component Contribution Analysis: media schimbarii fiecarei
        # componente / 3. Suma descrie schimbarea MEDIE a scorului principal;
        # nu este o descompunere a diferentei dintre mediane.
        parts=m[(m.fingerprint==name)&m.formula.isin(['D_NN','D_local','D_scaf'])]
        for component,part in parts.groupby('formula'):
            delta=part.delta_PDCNS_minus_DCNS.mean()
            contributions.append(dict(fingerprint=name,component=component,
                mean_component_change=delta,mean_Eq4_contribution=delta/3))
    atomic_csv(pd.DataFrame(summaries), result_file(out, ANALYSIS_DIRS[3], 'DCNS_vs_PDCNS_Eq4_summary.csv'))
    atomic_csv(pd.DataFrame(contributions), result_file(out, ANALYSIS_DIRS[4], 'DCNS_vs_PDCNS_Eq4_contributions.csv'))
    # PAS 10 - Indexed Coverage Comparison: numai cu inventarul Step 6.1 si ECFP4.
    # Compara praguri Tc=0.70/0.80/0.90 pentru acoperirea indexata, virala,
    # vecinul global fara identitate si maximul global care include potrivirea.
    if coverage is not None and 'ECFP4' in completed:
        g=primary[primary.fingerprint=='ECFP4']
        audit=coverage.merge(g[['inchikey','S_NN','exact_InChIKey_in_patents']],
                              on='inchikey',validate='one_to_one')
        exact=pd.DataFrame(policy,columns=['id','inchikey','group','fingerprint','k',
            'exact_Tc','baseline','excluding_match','retaining_match','delta'])
        audit=audit.merge(exact.loc[(exact.fingerprint=='ECFP4')&(exact.k==10),
                          ['inchikey','exact_Tc']],on='inchikey',how='left',validate='one_to_one')
        audit['exact_Tc']=pd.to_numeric(audit.exact_Tc)
        audit['global_max_Tc']=audit[['S_NN','exact_Tc']].max(axis=1)
        flags={}
        for threshold in (.70,.80,.90):
            for col in ('Patent_MaxTc','viral_max_Tc','S_NN','global_max_Tc'):
                key=f'{col}_ge_{threshold:.2f}'
                cutoff=threshold if col in ('S_NN','global_max_Tc') else float(np.float32(threshold))
                audit[key]=audit[col].ge(cutoff)
                flags[key]=audit[key]
        flags['exact_InChIKey_in_patents']=audit.exact_InChIKey_in_patents
        atomic_csv(audit, result_file(out, ANALYSIS_DIRS[10], 'R45_query_inventory.csv'))
        atomic_csv(pd.DataFrame([dict(inventory_a=left, inventory_b=right, n_a=int(a.sum()), n_b=int(b.sum()), intersection=int((a & b).sum()), only_a=int((a & ~b).sum()), only_b=int((b & ~a).sum())) for (left, a) in flags.items() for (right, b) in flags.items()]), result_file(out, ANALYSIS_DIRS[10], 'R45_inventory_comparison.csv'))
    # PAS 03 - export pentru toate cele sapte formulari comune si acord de rang.
    atomic_csv(m, result_file(out, ANALYSIS_DIRS[3], 'DCNS_vs_PDCNS.csv'))
    comp=[]
    for (name,form),g in m.groupby(['fingerprint','formula']):
        if len(g)!=n: raise ValueError('Incomplete Step5 match')
        comp.append(dict(fingerprint=name,formula=form,**agreement(g.score_conventional.to_numpy(),g.score_patent.to_numpy())))
    atomic_csv(pd.DataFrame(comp), result_file(out, ANALYSIS_DIRS[3], 'DCNS_vs_PDCNS_agreement.csv'))
    # PAS 03 - figurile DCNS vs. P-DCNS; PAS 02 - figurile AIM vs. CM.
    for name in completed:
        g=m[(m.fingerprint==name)&(m.formula=='Original')];fig,ax=plt.subplots(figsize=(5,5))
        for label,color in [('AIM','#4477AA'),('CM','#EE8844')]:
            h=g[g.group==label];ax.scatter(h.score_conventional,h.score_patent,label=label,c=color,alpha=.8)
        ax.set(xlabel='DCNS',ylabel='P-DCNS',xlim=(0,1),ylim=(0,1));ax.legend();savefig(fig,out,'fig_DCNS_vs_PDCNS_'+name,ANALYSIS_DIRS[3])
        g=base[base.fingerprint==name];fig,ax=plt.subplots(figsize=(5,4));ax.boxplot([g[g.group==l].score for l in ['AIM','CM']],tick_labels=['AIM','CM']);ax.set(ylabel='P-DCNS',ylim=(0,1));savefig(fig,out,'fig_PDCNS_AIM_CM_'+name,ANALYSIS_DIRS[2])
    manifest=dict(scan_backend='PyCUDA exact Tanimoto and tile top-30',gpu_device=a.gpu_device,gpu_batch=a.gpu_batch,cpu_workers=a.cpu_workers,fingerprint_cache_format='lossless RDKit binary shards, NumPy without pickle',fingerprint_cache_directory=REFERENCE_DIR+'/cpu_fingerprints',exact_identity_cache=True,cpu_task_rows=a.cpu_task_rows,fp_chunk_rows=a.fp_chunk_rows,output_layout='analysis_subfolders',analysis_directories=ANALYSIS_DIRS,execution_directory=EXECUTION_DIR,output_numbering='creation_order_per_subfolder',csv_grouping='one file per type; lot metadata in columns',minimum_prefix_digits=3,reference_storage='CSV.GZ',reference_directory=REFERENCE_DIR,csv_gzip_only=True,incremental_directory='by_analysis_subfolder',primary_weights=[1/3]*3,holm_family="all selected fingerprints and formulations at k=10 in AIM_CM_effects.csv; selected fingerprints for Eq. (4) only in AIM_CM_effects_Eq4.csv",release_label=a.release,reference_unique=nr,reference_input_rows=a.expected_rows,reference_meta=dict(reference.meta),calibration_n=len(cal),seed=a.seed,k=KS,fingerprints=a.fingerprints,completed_fingerprints=completed,status='complete' if complete else 'partial',holm_family_complete=complete,bootstrap=a.boot,query_n=n,exact_matches_excluded=True,scaffold_empty_is_not_novel=True,reference_scope='All supplied compound parquet files; no similarity cutoff or patent jurisdiction filter',limitations='Release label and completeness must be verified by user. Retrospective structural novelty, not patentability. Molecule-level bootstrap; not scaffold-independent inference. Alternative scores use reference percentile calibration. Top-decile includes ties.',rdkit=rdBase.rdkitVersion)
    atomic_text(result_file(out, EXECUTION_DIR, 'manifest.json'), json.dumps(manifest,indent=2))
    progress(a, 'complete' if complete else 'fingerprint_published', force=True,
             completed_fingerprints=list(completed), requested_fingerprints=a.fingerprints,
             results_complete=complete)
    print('Published results:', ', '.join(completed), '(complete)' if complete else '(partial)', flush=True)


def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--compounds',nargs='+',default=None,type=Path,help='Full compounds parquet file(s); default: compounds parquet files next to script');p.add_argument('--queries',type=Path,default=None);p.add_argument('--coverage',type=Path,help='Optional Step 6.1 R45_indexed_viral_inventory.csv');p.add_argument('--step5',type=Path,default=None);p.add_argument('--out',type=Path,default=result_root("6.2g", root));p.add_argument('--batch',type=int,default=128);p.add_argument('--min-free-gib',type=float,default=5);p.add_argument('--checkpoint-every',type=int,default=5);p.add_argument('--calibration-n',type=int,default=800);p.add_argument('--seed',type=int,default=DEFAULT_SEED);p.add_argument('--boot',type=int,default=2000);p.add_argument('--fingerprints',nargs='+',choices=FPS,default=FPS);p.add_argument('--release',default='2026-10-06');p.add_argument('--worker-rows',type=int,default=100000);p.add_argument('--check-reference','--check-db',dest='check_reference',action='store_true',help='Validate CSV.GZ reference contents and deduplication');p.add_argument('--reference-chunk-rows',type=int,default=10000,help='Rows per CSV.GZ reference preparation checkpoint; keep unchanged when resuming');p.add_argument('--publish-every',type=float,default=60,help='Seconds between progress/partial-neighbor exports (0: every checkpoint); completed fingerprints are always published');p.add_argument('--internal-worker',action='store_true',help=argparse.SUPPRESS);p.add_argument('--cpu-workers',type=int,default=8,help='CPU processes (default: 8; 1 runs serially)');p.add_argument('--fp-chunk-rows',type=int,default=4096,help='Rows per lossless fingerprint cache shard; existing caches retain their shard size');p.add_argument('--cpu-task-rows',type=int,default=256,help='Molecules per parallel generation task');p.add_argument('--gpu-device',type=int,default=0);p.add_argument('--gpu-batch',type=int,default=4096);p.add_argument('--gpu-self-test',action='store_true');a=p.parse_args()
    if a.gpu_device<0 or a.gpu_batch<1: p.error('Invalid CUDA device or batch size')
    if a.gpu_self_test:
        gpu_self_test(a.gpu_device); return
    a.out = a.out.resolve()
    if a.cpu_workers<1 or a.cpu_workers>61 or a.fp_chunk_rows<1 or a.cpu_task_rows<1:
        p.error('Invalid CPU workers (1..61) or cache/task chunk size')
    if a.step5 is None:
        a.step5 = result_root("5.0", root)
    if a.queries is None:
        a.queries = a.step5 if a.step5.suffix.lower() == '.zip' else a.step5 / '00 - dataset' / 'analysis_dataset_from_step1.csv'
    if a.coverage is None:
        candidate=result_root("6.1", root)/'03 - coverage and scores'/'R45_indexed_viral_inventory.csv'
        if candidate.is_file():
            a.coverage=candidate
    if len(set(a.fingerprints)) != len(a.fingerprints): p.error('Choose each fingerprint only once')
    if a.worker_rows<1 or a.reference_chunk_rows<1: p.error('Invalid worker/reference chunk size')
    if not np.isfinite(a.publish_every) or a.publish_every < 0: p.error('Invalid publish interval')
    if a.batch<1 or a.calibration_n<2 or a.boot<1 or a.checkpoint_every<1 or a.min_free_gib<0: p.error('Invalid batch/calibration/bootstrap size')
    import pyarrow.parquet as pq
    if a.compounds is None:
        candidates=sorted(set(root.glob('*.parquet')) | set((root/'surechembl').glob('*.parquet')))
        if (root/'surechembl'/'compounds.parquet').is_file():
            candidates=[root/'surechembl'/'compounds.parquet']
        elif (root/'compounds.parquet').is_file():
            candidates=[root/'compounds.parquet']
    else:
        candidates=sorted(set(q.resolve() for x in a.compounds for q in (x.rglob('*.parquet') if x.is_dir() else [x])))
    paths=[]
    for path in candidates:
        if not path.is_file():
            p.error(f'File not found: {path}')
        name=path.stem.lower()
        if a.compounds is None and any(token in name for token in ('map','mapping','hits','search','metadata','edges','novelty','score')):
            print(f'Skipping non-structure file: {path.name}',flush=True)
            continue
        try:
            columns=pq.ParquetFile(path).schema_arrow.names
        except Exception as exc:
            p.error(f'Cannot read parquet {path}: {exc}')
        if 'smiles' not in columns:
            if a.compounds is not None: p.error(f'Explicit input has no smiles column: {path}')
            print(f'Skipping file without smiles: {path.name}',flush=True)
            continue
        if a.compounds is None and 'compound' not in name:
            print(f'Skipping non-compound file: {path.name}',flush=True)
            continue
        paths.append(path)
    if not paths:
        p.error(f'No valid compound parquet with smiles column found in {root}. Use --compounds to specify full reference files.')
    a.expected_rows = sum(pq.ParquetFile(path).metadata.num_rows for path in paths)
    print(f'SureChEMBL compound files: {len(paths)}',flush=True)
    for path in paths: print(path,flush=True)
    d,qr=query_data(a.queries);n=len(qr);out=a.out;initialize_output_layout(out)
    global _incremental_out
    _incremental_out = out
    a.query_n = n
    progress(a, 'validating_inputs', force=True, requested_fingerprints=a.fingerprints)
    from step0e_molecular_registry import load_registry
    registry, _, _, _ = load_registry(root)
    expected_queries = set(registry.loc[registry.set.eq('Literature'), ['inchikey','method']].itertuples(index=False,name=None))
    if set(d[['inchikey','group']].itertuples(index=False,name=None)) != expected_queries:
        raise ValueError('Step 6.2 queries do not match the current Step 1 literature registry')
    # PAS 03 - intrarea conventionala trebuie sa fie valida inaintea scanarii mari.
    old=load_step5(a.step5,d,a.fingerprints)
    # PAS 10 - incarcarea optionala a inventarului de acoperire din Step 6.1.
    coverage=None
    if a.coverage is not None:
        coverage=pd.read_csv(a.coverage,dtype={'Compound_ID':str})
        keys=['inchikey','Group']
        expected=set(d[['inchikey','group']].itertuples(index=False,name=None))
        if coverage.duplicated(keys).any() or set(coverage[keys].itertuples(index=False,name=None))!=expected:
            raise ValueError('Step 6.1 inventory does not match the query groups and InChIKeys')
    disk_check(out,a.min_free_gib)
    reference=open_reference(out,a);prepare(reference,paths,a);nr=reference.unique
    if nr<=max(KS): raise ValueError('Reference too small')
    # PAS 01 / pregatirea PAS 08 - acelasi esantion de ancore este folosit la
    # calibrare; implicit pana la 800 de molecule, ales cu samanta a.seed.
    sample_sig=hashlib.sha256(json.dumps([dict(reference.meta),a.seed,a.calibration_n],sort_keys=True).encode()).hexdigest()
    sample_path=result_file(out, ANALYSIS_DIRS[1], f'calibration_sample_{sample_sig[:20]}.json')
    if sample_path.exists(): cal=[tuple(r) for r in json.loads(sample_path.read_text())]
    else:
        cal=sample(reference,min(a.calibration_n,nr),a.seed,a)
        atomic_text(sample_path,json.dumps(cal))
    rows=qr+cal
    atomic_csv(pd.DataFrame(cal,columns=['inchikey','smiles','scaffold']), result_file(out, ANALYSIS_DIRS[1], 'calibration_sample.csv'))
    absent=scaffold_absence(reference,rows,out,hashlib.sha256(json.dumps([sample_sig,rows]).encode()).hexdigest(),a); exact_lookup=exact_identity_lookup(reference,qr,out); exact=[r[0] in exact_lookup for r in qr]
    signature=hashlib.sha256(json.dumps([dict(reference.meta),rows,rdBase.rdkitVersion],sort_keys=True).encode()).hexdigest()
    allrows=[];params=[];effects=[];policy=[];anchor_checks=[];rng=np.random.default_rng(a.seed)
    completed=[]
    # PAS 01..09 - bucla pe fingerprint-uri, implicit ECFP4, RDKit, MACCS,
    # Morgan_counts. PAS 07 compara ulterior rezultatele intre ele.
    for name in a.fingerprints:
        cache=result_file(out, REFERENCE_DIR, f'top_{name}_{signature[:20]}.npy')
        if cache.exists(): top=np.load(cache,allow_pickle=False)
        else:
            top=scan(reference,rows,name,a.batch,logical_output(cache).with_suffix('.checkpoint.npz'),a); cache=reserve_output(cache);tmp=cache.with_suffix('.tmp.npy');np.save(tmp,top);tmp.replace(cache)
        if top.shape!=(len(rows),max(KS)) or not np.isfinite(top).all(): raise ValueError(f'Invalid fingerprint cache: {cache}')
        progress(a, 'scoring', force=True, fingerprint=name,
                 completed_fingerprints=list(completed), requested_fingerprints=a.fingerprints)
        # PAS 09 - similaritatea cu molecula de aceeasi identitate este calculata
        # separat; scanarea principala exclude potrivirile de InChIKey complet.
        exact_tcs = {}
        for i, has_match in enumerate(exact):
            if has_match:
                candidate = exact_lookup[qr[i][0]]
                exact_tcs[i] = DataStructs.TanimotoSimilarity(
                    fp(Chem.MolFromSmiles(qr[i][1]),name),
                    fp(Chem.MolFromSmiles(candidate),name))
        # PAS 06 - Neighborhood Sensitivity: k=5,10,20,30.
        # PAS 01 + PAS 05 - scores() calculeaza componentele, reperul pentru k
        # curent si toate cele noua variante ale scorului.
        for k in KS:
            f,base,w,nn,loc=scores(top,absent,n,k);params.append(dict(fingerprint=name,k=k,baseline=base,w_NN=w[0],w_local=w[1],w_scaf=w[2]))
            # PAS 09 - reintroducerea potrivirii identice in top-k, cu acelasi
            # reper local. In scorul cu potrivire, componenta scaffold este zero;
            # analiza urmareste scorul principal, nu recalibreaza intregul model.
            for i, tc in exact_tcs.items():
                retained = np.sort(np.r_[top[i,:k],tc])[-k:]
                score = (1-retained.max()+np.clip(1-retained.mean()/base,0,1))/3
                policy.append(dict(id=d.id[i],inchikey=d.inchikey[i],group=d.group[i],
                    fingerprint=name,k=k,exact_Tc=tc,baseline=base,excluding_match=f['Original'][i],
                    retaining_match=score,delta=score-f['Original'][i]))
            # PAS 08 - Calibration Anchor Sensitivity, numai la k=10 / Original.
            # Se iau primele 100,200,400,800 de ancore din acelasi esantion:
            # subseturi imbricate, o singura secventa; nu repetari independente.
            # Marimile se limiteaza la numarul de ancore disponibil.
            if k == 10:
                for size in sorted({min(x,len(cal)) for x in (100,200,400,800,len(cal))}):
                    subset_base = max(float(np.median(loc[n:n+size])),1e-6)
                    value = ((1-nn[:n])+np.clip(1-loc[:n]/subset_base,0,1)+absent[:n])/3
                    anchor_checks.append(dict(fingerprint=name,k=k,n_anchors=size,
                        n_reference=nr,baseline=subset_base,
                        **agreement(f['Original'][:n],value)))
            # PAS 01 + PAS 05 - scoruri pe molecula pentru toate formularile.
            for form,v in f.items():
                for i in range(n): allrows.append(dict(id=d.id[i],inchikey=d.inchikey[i],group=d.group[i],fingerprint=name,k=k,formula=form,score=v[i],S_NN=nn[i],Slocal=loc[i],scaffold_absent=absent[i],exact_InChIKey_in_patents=exact[i]))
                # PAS 02 - comparatia AIM-CM se calculeaza numai la k=10,
                # separat pentru fiecare fingerprint si fiecare formulare.
                if k==10: effects.append(dict(fingerprint=name,formula=form,**effect(v[:n][d.group=='AIM'],v[:n][d.group=='CM'],rng,a.boot)))
            # Salvare imediata a analizelor disponibile pentru acest FP/k.
            save_subexperiment(a, name, k, d, cal, f, nn, loc, absent, nr,
                               allrows, params, effects, policy, anchor_checks)
        completed.append(name)
        publish_results(a, reference, d, cal, nr, old, coverage, allrows, params,
                        effects, policy, anchor_checks, completed)
    reference.close();print('Completed:',out,flush=True)
if __name__=='__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        if '--gpu-self-test' in sys.argv: raise
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument('--out', type=Path, default=result_root('6.2g'))
        options, _ = parser.parse_known_args()
        failure_status(options.out.resolve(), 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', exc)
        raise
