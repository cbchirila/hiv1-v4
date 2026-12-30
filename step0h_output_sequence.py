"""One durable creation-order filename sequence for Step 6.2 outputs."""
from pathlib import Path
import csv
import gzip
import os
import re

_stores = {}
INDEX_NAME = '001_file_index.csv.gz'


def _label(name):
    name = Path(name).name
    extensions = ('.csv.gz','.npz','.npy','.json','.png','.pdf','.lock','.csv')
    extension = next((ext for ext in extensions if name.endswith(ext)), '')
    stem = name[:-len(extension)] if extension else name
    stem = re.sub(r'^\d+_', '', stem)
    stem = re.sub(r'_[0-9a-f]{12,}(?=_|$)', '', stem)
    stem = re.sub(r'_(part|run|pass|rows|event)\d+', '', stem)
    words = {'5':'five','10':'ten','20':'twenty','30':'thirty'}
    stem = re.sub(r'_k0*(5|10|20|30)(?!\d)', lambda m:'_k_'+words[m[1]], stem)
    stem = stem.replace('top30','top_neighbors')
    stem = re.sub(r'\d+', '', stem)
    stem = re.sub(r'[^A-Za-z_]+', '_', stem)
    stem = re.sub(r'_+', '_', stem).strip('_') or 'output'
    return stem[:180]+extension


class OutputSequence:
    def __init__(self, root):
        self.root=Path(root).resolve()
        self.index=self.root/INDEX_NAME
        self.entries={}
        self.physical=set()
        self.stamp=None

    def load(self):
        if not self.index.exists():
            self.entries={}; self.physical=set(); self.stamp=None
            return
        stat=self.index.stat()
        stamp=(stat.st_mtime_ns,stat.st_size)
        if stamp==self.stamp:
            return
        with gzip.open(self.index,'rt',encoding='utf-8',newline='') as handle:
            reader=csv.reader(handle)
            if next(reader,None)!=['logical_name','filename']:
                raise ValueError(f'Invalid output filename index: {self.index}')
            rows=list(reader)
        if any(len(row)!=2 for row in rows):
            raise ValueError('Invalid output filename index row')
        entries=dict(rows)
        if len(entries)!=len(rows) or len(set(entries.values()))!=len(rows):
            raise ValueError('Duplicate output filename index entries')
        if entries.get('@index')!=INDEX_NAME:
            raise ValueError('Missing output filename index identity')
        for filename in entries.values():
            if Path(filename).name!=filename or not re.match(r'^\d{3,}_[A-Za-z_]+(?:\.[A-Za-z]+)*$',filename):
                raise ValueError(f'Invalid numbered output filename: {filename}')
        numbers=[int(filename.split('_',1)[0]) for filename in entries.values()]
        if len(set(numbers))!=len(numbers):
            raise ValueError('Duplicate output sequence numbers')
        self.entries=entries
        self.physical=set(entries.values())
        self.stamp=stamp

    def save(self):
        self.root.mkdir(parents=True,exist_ok=True)
        tmp=self.index.with_name(self.index.name+'.tmp')
        with gzip.open(tmp,'wt',encoding='utf-8',newline='',compresslevel=3) as handle:
            writer=csv.writer(handle)
            writer.writerow(('logical_name','filename'))
            writer.writerows(self.entries.items())
        with open(tmp,'r+b') as handle:
            os.fsync(handle.fileno())
        os.replace(tmp,self.index)
        stat=self.index.stat()
        self.stamp=(stat.st_mtime_ns,stat.st_size)
        self.physical=set(self.entries.values())

    def lookup(self,name):
        self.load()
        if name in self.physical:
            return self.root/name
        return self.root/self.entries.get(name,name)

    def reserve(self,name,label=None,fresh=False):
        self.load()
        if not fresh:
            if name in self.physical:
                return self.root/name
            if name in self.entries:
                return self.root/self.entries[name]
        if not self.entries:
            # Do not silently adopt a previous, differently numbered result tree.
            if self.root.exists() and any(self.root.iterdir()):
                raise ValueError('Use an empty output directory for creation-order filenames; previous files are preserved')
            self.entries={'@index':INDEX_NAME}
            self.save()
        number=max(int(filename.split('_',1)[0]) for filename in self.entries.values())+1
        if fresh:
            name=f'@event:{number}'
        filename=f'{number:03d}_{_label(label if label is not None else name)}'
        self.entries[name]=filename
        self.save()
        return self.root/filename


def sequence(root):
    key=str(Path(root).resolve())
    if key not in _stores:
        _stores[key]=OutputSequence(root)
    return _stores[key]


def output_file(root,logical_name):
    return sequence(root).lookup(logical_name)


def known_output(path):
    path=Path(path)
    return sequence(path.parent).lookup(path.name)


def reserve_output(path):
    path=Path(path)
    return sequence(path.parent).reserve(path.name)


def logical_output(path):
    path=Path(path)
    store=sequence(path.parent)
    store.load()
    for logical,physical in store.entries.items():
        if physical==path.name and not logical.startswith('@'):
            return path.parent/logical
    return path


def new_output_file(root,label):
    return sequence(root).reserve('',label=label,fresh=True)


def registered_logicals(root):
    store=sequence(root)
    store.load()
    return tuple(store.entries)
