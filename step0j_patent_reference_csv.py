"""Bounded-memory CSV.GZ patent reference with resumable external sorting.

All persistent reference data, manifests and preparation checkpoints are CSV.GZ.
First-occurrence order is retained after exact InChIKey deduplication.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import heapq
import json
import os
from step0i_csv_groups import write_reference, read_reference, reference_exists, has_reference_artifacts

FIELDS = ('source_row', 'inchikey', 'smiles', 'scaffold')
FAN_IN = 32


def write_csv(path,fields,rows):
    return write_reference(path,fields,rows)


def read_csv(path,fields):
    yield from read_reference(path,fields)


def read_meta(path):
    if not reference_exists(path):
        return {}
    rows = list(read_csv(path, ('key', 'value')))
    result = dict(rows)
    if len(result) != len(rows):
        raise ValueError(f'Duplicate metadata keys: {path}')
    return result


def write_meta(path, values):
    write_csv(path, ('key', 'value'), sorted((key, str(value)) for key,value in values.items()))


class CsvRun:
    """An ordered sequence of bounded-size gzip parts and a compact CSV index."""
    def __init__(self, path, limit=None, fresh=False):
        self.path = Path(path)
        self.root = self.path.parent
        self.index = self.path.with_name(self.path.name+'_index.csv.gz')
        self.parts = []
        if reference_exists(self.index) and not fresh:
            self.parts = [(name, int(count)) for name,count in read_csv(self.index, ('file','rows'))]
        if limit is not None:
            if limit > len(self.parts):
                raise ValueError(f'Run checkpoint exceeds index: {self.path}')
            self.parts = self.parts[:limit]
        for name,count in self.parts:
            part = (self.root/name).resolve()
            if Path(name).name!=name or part.parent!=self.root.resolve() or count < 0:
                raise ValueError(f'Invalid part index: {self.index}')

    @property
    def count(self):
        return sum(count for _,count in self.parts)

    def persist(self):
        write_csv(self.index, ('file','rows'), self.parts)

    def append(self, rows):
        if rows:
            path = self.root/f'{self.path.name}_part{len(self.parts)+1:09d}.csv.gz'
            path=write_csv(path, FIELDS, rows)
            self.parts.append((path.relative_to(self.root).as_posix(),len(rows)))
        self.persist()

    def rows(self, skip=0):
        if skip < 0:
            raise ValueError('Negative reference offset')
        for name,count in self.parts:
            if skip >= count:
                skip -= count
                continue
            observed = 0
            for record in read_csv(self.root/name, FIELDS):
                observed += 1
                if skip:
                    skip -= 1
                    continue
                yield (int(record[0]), *record[1:])
            if observed != count:
                raise ValueError(f'Part count mismatch: {self.root/name}')
        if skip:
            raise ValueError('Checkpoint exceeds reference length')

    def part_rows(self, index):
        name,count = self.parts[index]
        values = [(int(r[0]), *r[1:]) for r in read_csv(self.root/name, FIELDS)]
        if len(values) != count:
            raise ValueError(f'Part count mismatch: {self.root/name}')
        return values


class CsvReference:
    def __init__(self, folder, chunk_rows=10000, worker_rows=100000,
                 on_progress=None, on_recycle=None, disk_check=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.folder/'100_reference_metadata.csv.gz'
        self.meta = read_meta(self.meta_path)
        self.chunk_rows = chunk_rows
        self.worker_rows = worker_rows
        self.on_progress = on_progress or (lambda *args, **kwargs: None)
        self.on_recycle = on_recycle or (lambda: None)
        self.disk_check = disk_check or (lambda: None)
        self.work = 0

    def save(self, **updates):
        self.meta.update({key:str(value) for key,value in updates.items()})
        write_meta(self.meta_path,self.meta)

    def tick(self, work, stage, **details):
        self.work += work
        self.on_progress(stage, **details)
        if self.work >= self.worker_rows:
            self.on_recycle()
            self.work = 0

    def raw_path(self, number, invalid=False):
        label='102_invalid_rows' if invalid else '101_candidates'
        return self.folder/f'{label}_part{number:09d}.csv.gz'

    def initial_run(self, kind, number):
        label='104_key_sorted' if kind=='01 - key sorted' else '106_source_sorted'
        return self.folder/f'{label}_run{number:09d}'

    def pass_run(self, kind, level, number):
        label='105_key_merged' if kind=='02 - key merging' else '107_source_merged'
        return self.folder/f'{label}_pass{level:03d}_run{number:09d}'

    def merge(self, inputs, output, by):
        """Checkpoint input cursor positions and output parts at each small block."""
        state_path = Path(output).with_name(Path(output).name+'_checkpoint.csv.gz')
        state = read_meta(state_path)
        identities = [str(run.path.relative_to(self.folder)) for run in inputs]
        signature = json.dumps([identities, [run.count for run in inputs], by])
        if state and state['signature'] != signature:
            raise ValueError(f'Merge input mismatch: {output}')
        if state.get('complete') == 'yes':
            result = CsvRun(output,limit=int(state['parts']))
            if result.count != int(state['rows']):
                raise ValueError('Invalid completed merge checkpoint')
            return result
        positions = json.loads(state.get('positions', json.dumps([0]*len(inputs))))
        if len(positions) != len(inputs) or any(p<0 or p>r.count for p,r in zip(positions,inputs)):
            raise ValueError('Invalid merge cursors')
        result = CsvRun(output,limit=int(state.get('parts','0')))
        last_key = state.get('last_key','')
        key = (lambda r: (r[1],r[0])) if by=='key' else (lambda r: (r[0],))
        iterators = [iter(run.rows(skip=p)) for run,p in zip(inputs,positions)]
        heap = []
        for i,iterator in enumerate(iterators):
            row = next(iterator,None)
            if row is not None:
                heapq.heappush(heap,(key(row),i,row))
        buffer = []
        consumed = 0

        def commit(complete=False):
            nonlocal consumed,buffer
            self.disk_check()
            result.append(buffer)
            write_meta(state_path,dict(signature=signature, positions=json.dumps(positions),
                       parts=len(result.parts),rows=result.count,last_key=last_key,
                       complete='yes' if complete else 'no'))
            count = consumed
            consumed = 0
            buffer = []
            self.tick(count, 'reference_key_merge' if by=='key' else 'reference_order_merge',
                      merge_rows_consumed=sum(positions),merge_rows_total=sum(r.count for r in inputs),
                      merge_rows_written=result.count,merge_job=str(Path(output).relative_to(self.folder)))

        try:
            while heap:
                _,index,row = heapq.heappop(heap)
                positions[index] += 1
                consumed += 1
                if by!='key' or row[1] != last_key:
                    buffer.append(row)
                if by=='key':
                    last_key = row[1]
                following = next(iterators[index],None)
                if following is not None:
                    heapq.heappush(heap,(key(following),index,following))
                if consumed >= self.chunk_rows or len(buffer)>=self.chunk_rows:
                    commit(complete=not heap)
            if consumed or buffer or not state or state.get('complete')!='yes':
                commit(complete=True)
        finally:
            for iterator in iterators:
                iterator.close()
        return result

    def prepare(self, paths, batches, standard, rdkit_version, expected_rows):
        signature = json.dumps([(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in paths])
        if self.meta:
            if (self.meta.get('checkpoint_version')!='csv-gz-grouped-1' or self.meta.get('signature')!=signature
                    or self.meta.get('rdkit')!=rdkit_version
                    or int(self.meta.get('chunk_rows','0'))!=self.chunk_rows):
                raise ValueError('CSV.GZ reference input/version/chunk-size mismatch; use a new output directory')
        else:
            # Unknown files are not treated as an empty reference.
            if has_reference_artifacts(self.folder):
                raise ValueError('Reference CSV.GZ folder has no reliable metadata; preserved unchanged')
            self.save(signature=signature,rdkit=rdkit_version,checkpoint_version='csv-gz-grouped-1',
                      chunk_rows=self.chunk_rows,complete='no',stage='standardization',
                      input=0,invalid=0,valid=0,unique=0,raw_parts=0)
        if self.meta.get('complete')=='yes':
            if int(self.meta['input'])!=expected_rows:
                raise ValueError('Completed reference input count differs from Parquet metadata')
            return

        if self.meta['stage']=='standardization':
            total = int(self.meta['input'])
            invalid = int(self.meta['invalid'])
            valid = int(self.meta['valid'])
            accepted,rejected = [],[]
            pending = 0

            def commit_raw():
                nonlocal accepted,rejected,pending
                if not pending:
                    return
                self.disk_check()
                number = int(self.meta['raw_parts'])+1
                write_csv(self.raw_path(number),FIELDS,accepted)
                write_csv(self.raw_path(number,invalid=True),('source_row','smiles'),rejected)
                self.save(input=total,invalid=invalid,valid=valid,raw_parts=number)
                count = pending
                accepted,rejected,pending = [],[],0
                self.tick(count,'standardization',input_rows=total,total_input_rows=expected_rows,
                          valid_rows=valid,invalid_rows=invalid,committed=True)

            for block in batches(skip=total):
                for smiles in block:
                    row = standard(smiles)
                    total += 1
                    pending += 1
                    if row is None:
                        invalid += 1
                        rejected.append((total,str(smiles)))
                    else:
                        valid += 1
                        accepted.append((total,*row))
                    if pending >= min(self.chunk_rows,self.worker_rows):
                        commit_raw()
                self.on_progress('standardization',input_rows=total,input_rows_committed=int(self.meta['input']),
                                 total_input_rows=expected_rows,valid_rows=valid,invalid_rows=invalid)
            commit_raw()
            if total != expected_rows:
                raise ValueError(f'Reference input count mismatch: {total} vs {expected_rows}')
            self.save(stage='key_sort',sorted_parts=0)

        if self.meta['stage']=='key_sort':
            count = int(self.meta['raw_parts'])
            for number in range(int(self.meta['sorted_parts'])+1,count+1):
                rows = [(int(r[0]),*r[1:]) for r in read_csv(self.raw_path(number),FIELDS)]
                rows.sort(key=lambda r:(r[1],r[0]))
                unique = []
                last = None
                for row in rows:
                    if row[1]!=last:
                        unique.append(row)
                    last=row[1]
                run=CsvRun(self.initial_run('01 - key sorted',number),fresh=True)
                run.append(unique)
                self.save(sorted_parts=number)
                self.tick(max(1,len(rows)),'reference_key_sort',parts_done=number,parts_total=count)
            if not count:
                CsvRun(self.initial_run('01 - key sorted',1),fresh=True).append([])
                count=1
            self.save(stage='key_merge',merge_pass=0,merge_count=count,merge_group_done=0)

        if self.meta['stage']=='key_merge':
            while int(self.meta['merge_count'])>1:
                count=int(self.meta['merge_count']); level=int(self.meta['merge_pass'])
                groups=(count+FAN_IN-1)//FAN_IN
                for group in range(int(self.meta['merge_group_done'])+1,groups+1):
                    numbers=range((group-1)*FAN_IN+1,min(group*FAN_IN,count)+1)
                    inputs=[CsvRun(self.initial_run('01 - key sorted',i) if level==0 else
                                   self.pass_run('02 - key merging',level,i)) for i in numbers]
                    self.merge(inputs,self.pass_run('02 - key merging',level+1,group),'key')
                    self.save(merge_group_done=group)
                self.save(merge_pass=level+1,merge_count=groups,merge_group_done=0)
            level=int(self.meta['merge_pass'])
            final=self.initial_run('01 - key sorted',1) if level==0 else self.pass_run('02 - key merging',level,1)
            self.save(stage='source_sort',key_run=final.relative_to(self.folder).as_posix(),source_sorted_parts=0)

        if self.meta['stage']=='source_sort':
            key_run=CsvRun(self.folder/self.meta['key_run'])
            count=len(key_run.parts)
            for number in range(int(self.meta['source_sorted_parts'])+1,count+1):
                rows=key_run.part_rows(number-1)
                rows.sort(key=lambda r:r[0])
                CsvRun(self.initial_run('03 - source sorted',number),fresh=True).append(rows)
                self.save(source_sorted_parts=number)
                self.tick(len(rows),'reference_order_sort',parts_done=number,parts_total=count)
            if not count:
                CsvRun(self.initial_run('03 - source sorted',1),fresh=True).append([])
                count=1
            self.save(stage='source_merge',merge_pass=0,merge_count=count,merge_group_done=0)

        if self.meta['stage']=='source_merge':
            while True:
                count=int(self.meta['merge_count']); level=int(self.meta['merge_pass'])
                groups=(count+FAN_IN-1)//FAN_IN
                for group in range(int(self.meta['merge_group_done'])+1,groups+1):
                    numbers=range((group-1)*FAN_IN+1,min(group*FAN_IN,count)+1)
                    inputs=[CsvRun(self.initial_run('03 - source sorted',i) if level==0 else
                                   self.pass_run('04 - source merging',level,i)) for i in numbers]
                    output=self.folder/'103_reference' if groups==1 else self.pass_run('04 - source merging',level+1,group)
                    self.merge(inputs,output,'source')
                    self.save(merge_group_done=group)
                if groups==1:
                    run=CsvRun(self.folder/'103_reference')
                    self.save(stage='ready',complete='yes',unique=run.count,reference_run='103_reference')
                    break
                self.save(merge_pass=level+1,merge_count=groups,merge_group_done=0)

    @property
    def unique(self):
        return int(self.meta['unique'])

    def rows(self, skip=0):
        if self.meta.get('complete')!='yes':
            raise ValueError('CSV.GZ reference is incomplete')
        for _,key,smiles,scaffold in CsvRun(self.folder/self.meta['reference_run']).rows(skip):
            yield key,smiles,scaffold

    def numbered_rows(self, skip=0):
        for ordinal,(key,smiles,_) in enumerate(self.rows(skip),skip+1):
            yield ordinal,key,smiles

    def find_queries(self, keys):
        wanted=set(keys); found={}
        for number,(key,smiles,_) in enumerate(self.rows(),1):
            if key in wanted:
                found[key]=smiles
                wanted.remove(key)
                if not wanted:
                    break
            if number%100000==0:
                self.on_progress('reference_identity_lookup',reference_rows_seen=number,
                                 unmatched_queries=len(wanted))
        return found

    def validate(self):
        run=CsvRun(self.folder/self.meta['reference_run'])
        last=0; observed=0; source_digest=0
        modulus=1<<256
        for row in run.rows():
            if row[0]<=last:
                raise ValueError('Reference source order is not strictly increasing')
            last=row[0]; observed+=1
            source_digest=(source_digest+int.from_bytes(hashlib.sha256(json.dumps(row).encode()).digest(),'big'))%modulus
        if observed!=self.unique:
            raise ValueError('Reference unique count mismatch')
        previous=None; count=0; key_digest=0
        for row in CsvRun(self.folder/self.meta['key_run']).rows():
            if previous is not None and row[1]<=previous:
                raise ValueError('Reference InChIKeys are not unique')
            previous=row[1]; count+=1
            key_digest=(key_digest+int.from_bytes(hashlib.sha256(json.dumps(row).encode()).digest(),'big'))%modulus
        if count!=observed or key_digest!=source_digest:
            raise ValueError('Deduplicated and source-ordered references differ')
        invalid=sum(1 for number in range(1,int(self.meta['raw_parts'])+1)
                    for _ in read_csv(self.raw_path(number,invalid=True),('source_row','smiles')))
        if invalid!=int(self.meta['invalid']) or int(self.meta['valid'])+invalid!=int(self.meta['input']):
            raise ValueError('Reference invalid/input counts differ')

    def close(self):
        """Readers are scoped generators; no persistent database connection."""
