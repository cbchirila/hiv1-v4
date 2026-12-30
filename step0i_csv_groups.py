"""Append-only CSV.GZ tables grouped by type, with indexed logical blocks.

A physical table has one header, even though its gzip stream has multiple
members. Index offsets permit bounded-memory reads/resume of individual lots.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import io
import json
import os
import re

from step0h_output_sequence import sequence, output_file, reserve_output

CONTEXT = ('_block_id','_batch_id','_logical_name','_revision')
INDEX_FIELDS = ('logical_name','kind','filename','offset','nbytes','nrows',
                'fields_json','batch_id','revision','block_id','sha256')
_stores = {}


class CsvGroups:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.records={}
        self.stamp=None

    @property
    def index(self):
        return output_file(self.root,'csv_blocks.csv.gz')

    def load(self):
        path=self.index
        if not path.exists():
            names=sequence(self.root)
            names.load()
            if any(name.startswith('@csv_group:') for name in names.entries):
                raise ValueError('Grouped CSV block index is missing; existing data files are preserved')
            self.records={}; self.stamp=None
            return
        stat=path.stat(); stamp=(stat.st_mtime_ns,stat.st_size)
        if self.stamp==stamp:
            return
        with gzip.open(path,'rt',encoding='utf-8',newline='') as handle:
            reader=csv.DictReader(handle)
            if reader.fieldnames!=list(INDEX_FIELDS):
                raise ValueError(f'Invalid grouped CSV index: {path}')
            records=list(reader)
        self.records={record['logical_name']:record for record in records}
        if len(self.records)!=len(records):
            raise ValueError('Duplicate grouped CSV block identities')
        for record in records:
            if (Path(record['filename']).name!=record['filename']
                    or any(int(record[key])<0 for key in ('offset','nbytes','nrows','revision','block_id'))):
                raise ValueError('Invalid grouped CSV block record')
        self.recover()
        self.stamp=stamp

    def recover(self):
        ends={}
        for record in self.records.values():
            ends[record['filename']]=max(ends.get(record['filename'],0),
                                       int(record['offset'])+int(record['nbytes']))
        names=sequence(self.root)
        names.load()
        for logical,filename in names.entries.items():
            if not logical.startswith('@csv_group:'):
                continue
            path=self.root/filename
            expected=ends.get(filename,0)
            if not path.exists():
                if expected:
                    raise ValueError(f'Missing grouped CSV data file: {path}')
                continue
            actual=path.stat().st_size
            if actual<expected:
                raise ValueError(f'Truncated committed CSV.GZ data: {path}')
            if actual>expected:
                # Only discard the uncommitted tail of this owned data file.
                if path.resolve().parent!=self.root:
                    raise ValueError('Grouped CSV recovery path escaped output root')
                with path.open('r+b') as handle:
                    handle.truncate(expected)
                    handle.flush(); os.fsync(handle.fileno())

    def save(self):
        path=reserve_output(self.root/'csv_blocks.csv.gz')
        tmp=path.with_name(path.name+'.tmp')
        with gzip.open(tmp,'wt',encoding='utf-8',newline='',compresslevel=3) as handle:
            writer=csv.DictWriter(handle,fieldnames=INDEX_FIELDS)
            writer.writeheader(); writer.writerows(self.records.values())
        with tmp.open('r+b') as handle:
            os.fsync(handle.fileno())
        os.replace(tmp,path)
        stat=path.stat(); self.stamp=(stat.st_mtime_ns,stat.st_size)

    def write(self,logical,kind,fields,rows,batch_id=None,fresh=False):
        self.load()
        fields=tuple(fields)
        if set(fields)&set(CONTEXT):
            raise ValueError('CSV payload columns conflict with lot metadata')
        if not re.fullmatch(r'[A-Za-z_]+',kind):
            raise ValueError(f'Invalid grouped CSV type: {kind}')
        rows=list(rows)
        if any(len(row)!=len(fields) for row in rows):
            raise ValueError('Grouped CSV payload row width mismatch')
        text=io.StringIO(newline='')
        writer=csv.writer(text); writer.writerow(fields); writer.writerows(rows)
        digest=hashlib.sha256(text.getvalue().encode('utf-8')).hexdigest()
        block_id=max((int(r['block_id']) for r in self.records.values()),default=0)+1
        if fresh:
            logical=f'@append:{kind}:{block_id}'
        old=self.records.get(logical)
        if old is not None and (old['kind']!=kind or tuple(json.loads(old['fields_json']))!=fields):
            raise ValueError(f'Grouped CSV schema/type changed for {logical}')
        if old is not None and old['sha256']==digest:
            return self.root/old['filename']
        for record in self.records.values():
            if record['kind']==kind and tuple(json.loads(record['fields_json']))!=fields:
                raise ValueError(f'Grouped CSV schema mismatch for type {kind}')
        if not self.index.exists():
            self.save()
        target=sequence(self.root).reserve(f'@csv_group:{kind}',label=kind+'.csv.gz')
        offset=max((int(r['offset'])+int(r['nbytes']) for r in self.records.values()
                    if r['filename']==target.name),default=0)
        if batch_id is None:
            match=re.search(r'_part(\d+)',logical)
            batch_id=int(match[1]) if match else block_id
        revision=int(old['revision'])+1 if old is not None else 1
        context=(block_id,batch_id,logical,revision)
        raw=io.StringIO(newline='')
        writer=csv.writer(raw)
        if offset==0:
            writer.writerow(CONTEXT+fields)
        writer.writerows((*context,*row) for row in rows)
        compressed=gzip.compress(raw.getvalue().encode('utf-8'),compresslevel=3,mtime=0)
        with target.open('r+b' if target.exists() else 'w+b') as handle:
            handle.seek(0,os.SEEK_END)
            if handle.tell()<offset:
                raise ValueError('Committed grouped CSV bytes are missing')
            handle.truncate(offset); handle.seek(offset)
            handle.write(compressed); handle.flush(); os.fsync(handle.fileno())
        record=dict(logical_name=logical,kind=kind,filename=target.name,offset=str(offset),
                    nbytes=str(len(compressed)),nrows=str(len(rows)),fields_json=json.dumps(fields),
                    batch_id=str(batch_id),revision=str(revision),block_id=str(block_id),sha256=digest)
        # A failed index commit must not become an in-memory commit either.
        previous=self.records.get(logical)
        self.records[logical]=record
        try:
            self.save()
        except BaseException:
            if previous is None:
                self.records.pop(logical,None)
            else:
                self.records[logical]=previous
            self.stamp=None
            raise
        return target

    def exists(self,logical):
        self.load()
        return logical in self.records

    def read(self,logical,fields):
        self.load()
        record=self.records.get(logical)
        if record is None:
            raise FileNotFoundError(f'Grouped CSV lot is not committed: {logical}')
        if tuple(json.loads(record['fields_json']))!=tuple(fields):
            raise ValueError(f'Unexpected CSV columns for {logical}')
        with (self.root/record['filename']).open('rb') as handle:
            handle.seek(int(record['offset']))
            compressed=handle.read(int(record['nbytes']))
        if len(compressed)!=int(record['nbytes']):
            raise ValueError('Truncated grouped CSV member')
        reader=csv.reader(io.StringIO(gzip.decompress(compressed).decode('utf-8'),newline=''))
        if int(record['offset'])==0 and next(reader,None)!=list(CONTEXT)+list(fields):
            raise ValueError('Invalid grouped CSV header')
        count=0
        for row in reader:
            if (len(row)!=len(fields)+len(CONTEXT)
                    or row[0]!=record['block_id'] or row[2]!=logical
                    or row[3]!=record['revision']):
                raise ValueError('Grouped CSV member metadata mismatch')
            count+=1
            yield row[len(CONTEXT):]
        if count!=int(record['nrows']):
            raise ValueError('Grouped CSV member count mismatch')


def store(root):
    key=str(Path(root).resolve())
    if key not in _stores:
        _stores[key]=CsvGroups(root)
    return _stores[key]


def reference_kind(name):
    if name.endswith('_checkpoint.csv.gz'):
        return 'merge_checkpoints'
    if name.endswith('_index.csv.gz'):
        return 'run_indexes'
    types={'100':'reference_metadata','101':'candidates','102':'invalid_rows',
           '103':'reference','104':'key_sorted','105':'key_merged',
           '106':'source_sorted','107':'source_merged'}
    try:
        return types[name[:3]]
    except KeyError:
        raise ValueError(f'Unknown reference CSV type: {name}')


def write_reference(path,fields,rows):
    path=Path(path)
    store(path.parent).write(path.name,reference_kind(path.name),fields,rows)
    # Sorting indexes address logical lots, not the shared physical filename.
    return path


def read_reference(path,fields):
    path=Path(path)
    yield from store(path.parent).read(path.name,fields)


def reference_exists(path):
    path=Path(path)
    return store(path.parent).exists(path.name)


def has_reference_artifacts(root):
    tables=store(root)
    tables.load()
    return any(name.startswith(('101_','102_','103_','104_','105_','106_','107_'))
               for name in tables.records)


def append_table(root,kind,fields,rows,logical=None,batch_id=None):
    return store(root).write(logical or '',kind,fields,rows,batch_id=batch_id,fresh=logical is None)
