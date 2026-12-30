#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 4: BitBIRCH binary CF-tree vs greedy iSIM, PAC-PCA/PAC-UMAP.

BitBIRCH-Lean (bblean) is required (no silent fallback). Independent CF tree is a control.
Install: python -m pip install bblean

pip install numpy pandas scipy scikit-learn rdkit matplotlib umap-learn
python step4_clustering_bitbirch_isim_pac.py --data-dir . --out "results - step4" --strict-counts
"""
from __future__ import annotations
from step0d_result_layout import result_root
from step0c_pipeline_config import SEEDS, DEFAULT_SEED
import argparse, json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans, DBSCAN, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
try:
    from umap import UMAP
except ImportError:
    UMAP = None
RDLogger.DisableLog('rdApp.*')

def curate(data_dir,out,strict):
    from step0e_molecular_registry import analysis_registry
    df,report,_,removed=analysis_registry(data_dir)
    report.to_csv(out/'dataset_curation_report.csv',index=False)
    removed.to_csv(out/'curation_removed_molecules.csv',index=False)
    df.to_csv(out/'dataset_clean.csv',index=False)
    expected=report.set_index('set').n_final.to_dict()
    observed=df.groupby('set').size().to_dict()
    if observed != expected:
        raise ValueError(f'Step 1 count mismatch: {observed} vs {expected}')
    return df

def features(df, fingerprint='ECFP4'):
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    d=166 if fingerprint=='MACCS' else 2048
    X=np.zeros((len(df),d),dtype=np.uint8); sc=[]
    for i,s in enumerate(df.smiles):
        mol=Chem.MolFromSmiles(s)
        if fingerprint=='Morgan_count':
            for bit,count in gen.GetCountFingerprint(mol).GetNonzeroElements().items(): X[i,bit]=min(count,8)
        elif fingerprint=='MACCS':
            arr=np.zeros(167,dtype=np.uint8); DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol),arr); X[i]=arr[1:]
        else:
            fp=gen.GetFingerprint(mol) if fingerprint=='ECFP4' else Chem.RDKFingerprint(mol,fpSize=2048)
            DataStructs.ConvertToNumpyArray(fp,X[i])
        scaf=MurckoScaffold.GetScaffoldForMol(mol)
        sc.append(Chem.MolToSmiles(scaf) if scaf is not None else '')
    return X,np.asarray(sc,dtype=object)

def binary_encoding(raw,fingerprint):
    if fingerprint!='Morgan_count': return raw
    # Exact min-max Tanimoto under cumulative binary encoding.
    return (raw[:,:,None]>=np.arange(1,9,dtype=np.uint8)).reshape(len(raw),-1).astype(np.uint8)

def isim_from_sums(ls,n):
    if n<2:return np.nan
    ls=np.asarray(ls,dtype=np.float64)
    a=np.sum(ls*(ls-1)*0.5)
    b=np.sum(ls*(n-ls))
    return float(a/(a+b)) if a+b>0 else np.nan

def greedy_diameter_isim(X,threshold,seed,candidates):
    """Incremental BF/diameter-iSIM leader approximation; NOT BitBIRCH.
    Every non-singleton cluster's aggregate iSIM >= threshold by construction.
    Candidate selection uses centroid Tanimoto, then verifies the iSIM threshold.
    """
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(X))
    sums=[];sizes=[];totals=[];labels=np.full(len(X),-1,dtype=np.int32)
    # Store centroid sums only on active bits; dense matrix allocated once.
    S=np.zeros((len(X),X.shape[1]),dtype=np.float32)
    for t,i in enumerate(order):
        x=X[i].astype(np.float32); active=np.flatnonzero(x); selected=-1
        if sizes:
            n=len(sizes); sz=np.asarray(sizes,dtype=np.float32)
            dot=S[:n,active].sum(axis=1)/sz
            sim=dot/(np.asarray(totals)/sz+len(active)-dot+1e-12)
            for j in np.argsort(-sim)[:candidates]:
                if isim_from_sums(S[j]+x,sizes[j]+1)>=threshold:
                    selected=int(j);break
        if selected<0:
            selected=len(sizes); S[selected]=x; sizes.append(1); totals.append(float(len(active)))
        else:
            S[selected]+=x; sizes[selected]+=1; totals[selected]+=len(active)
        labels[i]=selected
        if (t+1)%2000==0:print(f'  clustered {t+1}/{len(X)}; clusters={len(sizes)}',flush=True)
    return labels

def external_labels(path,df):
    t=pd.read_csv(path,dtype={'inchikey':str})
    if 'cluster' not in t:raise ValueError('External labels require cluster column')
    if 'inchikey' in t:
        if t.inchikey.duplicated().any():raise ValueError('Duplicate InChIKey in external labels')
        # The same molecule may appear in multiple curated sets; mapping by key intentionally repeats label.
        labs=df[['inchikey']].merge(t[['inchikey','cluster']],on='inchikey',how='left',validate='many_to_one')['cluster']
    elif 'row_index' in t:
        if t.row_index.duplicated().any():raise ValueError('Duplicate row_index')
        labs=df[['row_index']].merge(t[['row_index','cluster']],on='row_index',how='left',validate='one_to_one')['cluster']
    else:raise ValueError('Labels require inchikey or row_index')
    if labs.isna().any():raise ValueError(f'{labs.isna().sum()} molecules lack external labels')
    codes,_=pd.factorize(labs,sort=False)
    return codes.astype(np.int32)

def pnn(ref,coords,k):
    n=len(ref)
    if n<=k:return np.nan
    k=int(k)
    A=NearestNeighbors(n_neighbors=k+1,metric='euclidean').fit(ref).kneighbors(return_distance=False)
    B=NearestNeighbors(n_neighbors=k+1,metric='euclidean').fit(coords).kneighbors(return_distance=False)
    # sklearn kneighbors(X=None) excludes self; request exactly k instead below.
    A=A[:,:k];B=B[:,:k]
    return float(np.mean([len(set(a)&set(b))/k for a,b in zip(A,B)]))

def pnn_correct(ref,coords,k):
    # Explicit X=None semantics: self is excluded, so exactly k neighbors.
    if len(ref)<=k:return np.nan
    A=NearestNeighbors(n_neighbors=k,metric='euclidean').fit(ref).kneighbors(X=None,n_neighbors=k,return_distance=False)
    B=NearestNeighbors(n_neighbors=k,metric='euclidean').fit(coords).kneighbors(X=None,n_neighbors=k,return_distance=False)
    return float(np.mean([len(set(a)&set(b))/k for a,b in zip(A,B)]))

def official_bitbirch(X, threshold, branching, seed):
    from bblean import BitBirch
    nonzero=np.flatnonzero(X.any(axis=1)); zero=np.flatnonzero(~X.any(axis=1))
    if len(zero):
        labels=np.empty(len(X),dtype=int)
        if len(nonzero): labels[nonzero]=official_bitbirch(X[nonzero],threshold,branching,seed)
        labels[zero]=np.arange(len(zero))+(int(labels[nonzero].max())+1 if len(nonzero) else 0)
        return labels
    order=np.random.default_rng(seed).permutation(len(X))
    # Pack binary fingerprints; zero padding does not change Tanimoto.
    model=BitBirch(threshold=threshold, branching_factor=branching, merge_criterion="diameter")
    model.fit(np.ascontiguousarray(np.packbits(X[order],axis=1)))
    clusters=model.get_cluster_mol_ids()
    flat=np.concatenate([np.asarray(c,dtype=int) for c in clusters])
    if not np.array_equal(np.sort(flat),np.arange(len(X))):
        raise RuntimeError('BitBIRCH-Lean returned incomplete or duplicate assignments')
    labels=np.empty(len(X),dtype=int)
    for j,c in enumerate(clusters): labels[order[np.asarray(c,dtype=int)]]=j
    return labels

def neighborhood_scores(raw, norm, coords, k, seed, query=None, reference=None):
    # Fixed tie ordering, shared by both projections and both reference metrics.
    from scipy.spatial.distance import cdist
    n=len(raw); q=np.arange(n) if query is None else np.asarray(query)
    r=np.arange(n) if reference is None else np.asarray(reference)
    if len(r)-(query is None)<k:return None
    order=np.random.default_rng(seed).permutation(len(r)); r=r[order]
    A=raw[q].astype(float); B=raw[r].astype(float)
    dot=A@B.T; den=A.sum(1)[:,None]+B.sum(1)[None,:]-dot
    dt=1-np.divide(dot,den,out=np.zeros_like(dot),where=den>0)
    de=cdist(norm[q],norm[r]); dl=cdist(coords[q],coords[r])
    for d in (dt,de,dl): d[q[:,None]==r[None,:]]=np.inf
    low=np.argsort(dl,axis=1,kind='stable')[:,:k]
    return {name:float(np.mean([len(set(a)&set(b))/k for a,b in zip(np.argsort(d,axis=1,kind='stable')[:,:k],low)])) for name,d in [('Euclidean',de),('Tanimoto',dt)]}

def local_projection(X,labels,ks,seed,do_umap,min_umap,projection_raw=None):
    P=X if projection_raw is None else projection_raw
    Xn=P.astype(np.float32)/np.maximum(np.linalg.norm(P.astype(np.float32),axis=1,keepdims=True),1e-12)
    cp=np.full((len(X),2),np.nan); cu=cp.copy(); rows=[]
    for c in np.unique(labels):
        idx=np.flatnonzero(labels==c); m=len(idx); Z=Xn[idx]; raw=X[idx]
        if m<3:
            cp[idx]=0
            if m==2:cp[idx,0]=[-np.linalg.norm(Z[0]-Z[1])/2,np.linalg.norm(Z[0]-Z[1])/2]
            continue
        p=PCA(n_components=2,random_state=seed); xy=p.fit_transform(Z); cp[idx]=xy
        maps={'PAC-PCA':xy}
        if do_umap and m>=min_umap:
            u=UMAP(n_components=2,n_neighbors=min(15,m-1),min_dist=.1,metric='euclidean',random_state=seed,init='random'); cu[idx]=u.fit_transform(Z);maps['PAC-UMAP']=cu[idx]
        for method,coords in maps.items():
            for k in ks:
                if m>k:
                    for metric,val in neighborhood_scores(raw,Z,coords,k,seed).items():
                        rows.append(dict(cluster=int(c),n_mol=m,method=method,k=k,P_NN=val,reference_metric=metric,evaluation='in_sample',n_queries=m,n_train=m,n_candidates=m-1))
        # Internal held-out projection conditional on the full-data partition.
        # Split by identical fingerprint, preventing identical vectors across folds.
        if do_umap and m>=max(min_umap,8):
            _,inv=np.unique(raw,axis=0,return_inverse=True); groups=np.unique(inv)
            rng=np.random.default_rng(seed); rng.shuffle(groups)
            test=np.flatnonzero(np.isin(inv,groups[:max(1,len(groups)//5)])); train=np.setdiff1d(np.arange(m),test)
            if len(train)>=max(4,min_umap-1) and len(test):
                for method,model in [('PAC-PCA',PCA(n_components=2,random_state=seed)),('PAC-UMAP',UMAP(n_components=2,n_neighbors=min(15,len(train)-1),min_dist=.1,random_state=seed,init='random'))]:
                    coords=np.empty((m,2)); coords[train]=model.fit_transform(Z[train]);coords[test]=model.transform(Z[test])
                    for k in ks:
                        if len(train)>=k:
                            for metric,val in neighborhood_scores(raw,Z,coords,k,seed,test,train).items():
                                rows.append(dict(cluster=int(c),n_mol=m,method=method,k=k,P_NN=val,reference_metric=metric,evaluation='heldout_projection',n_queries=len(test),n_train=len(train),n_candidates=len(train)))
    return cp,cu,pd.DataFrame(rows,columns=['cluster','n_mol','method','k','P_NN','reference_metric','evaluation','n_queries','n_train','n_candidates'])

def cluster_metrics(labels,X,scaffolds,method):
    rows=[]
    for c in np.unique(labels):
        if c<0:continue
        idx=np.flatnonzero(labels==c)
        s=X[idx].sum(axis=0,dtype=np.int64)
        sc=scaffolds[idx]
        rows.append(dict(method=method,cluster=int(c),n_mol=len(idx),
                         iSIM=isim_from_sums(s,len(idx)),
                         n_scaffolds=len(set(sc)-{''}),n_no_scaffold=int(np.sum(sc==''))))
    return pd.DataFrame(rows)

def plot_top(tables,path,top):
    fig,axes=plt.subplots(3,1,figsize=(13,13))
    for ax,(name,tab) in zip(axes,tables.items()):
        t=tab.sort_values('n_mol',ascending=False).head(top)
        x=np.arange(len(t))
        ax.bar(x-.18,t.n_mol,width=.36,label='Molecules',color='#4677ac')
        ax.bar(x+.18,t.n_scaffolds,width=.36,label='Murcko scaffolds',color='#e6a44e')
        ax.set_xticks(x,t.cluster.astype(str),rotation=90,fontsize=7)
        ax.set_ylabel('Count');ax.set_title(name,loc='left',fontweight='bold')
        ax2=ax.twinx();ax2.plot(x,t.iSIM,'o-',color='#24845a',markersize=3,label='iSIM')
        ax2.set_ylim(0,1.05);ax2.set_ylabel('Intra-cluster iSIM')
        ax.legend(loc='upper right',fontsize=7)
    fig.tight_layout();fig.savefig(path,dpi=250,bbox_inches='tight');plt.close(fig)


# -----------------------------------------------------------------------------
# Explicit binary CF tree: a transparent BitBIRCH implementation.
# It is NOT claimed to be bit-for-bit identical to the authors' implementation.
# CF sufficient statistics: n, per-bit counts; cluster similarity is iSIM.
# Binary diameter = 1 - iSIM, i.e. diameter 0.35 corresponds to iSIM >= 0.65.
# A threshold on iSIM (similarity) is NOT interchangeable with diameter threshold.
# -----------------------------------------------------------------------------
class _CFNode:
    def __init__(self, leaf=True):
        self.leaf=leaf; self.children=[]; self.n=0
        self.s=None
    def update(self):
        self.n=sum(c.n for c in self.children)
        self.s=sum((c.s for c in self.children),np.zeros_like(self.children[0].s)) if self.children else None

class _CFEntry:
    def __init__(self,x,idx):
        self.n=1;self.s=x.astype(np.float64).copy();self.members=[int(idx)]
    def absorb(self,x,idx):
        self.n+=1;self.s+=x;self.members.append(int(idx))

def _cf_sim(a,b):
    # centroid Tanimoto is used ONLY for choosing a tree branch, not as diameter.
    aa=a.s/a.n;bb=b.s/b.n
    dot=float(aa@bb)
    return dot/(float(aa.sum()+bb.sum())-dot+1e-12)

def _cf_split(node,branching):
    if len(node.children)<=branching:return None
    children=node.children
    # Choose maximally dissimilar seeds, then assign to nearer seed.
    sims=np.array([[_cf_sim(a,b) for b in children] for a in children])
    i,j=np.unravel_index(np.argmin(sims+np.eye(len(children))*2),sims.shape)
    a=_CFNode(node.leaf);b=_CFNode(node.leaf)
    for t,c in enumerate(children):
        if t==i:a.children.append(c)
        elif t==j:b.children.append(c)
        elif _cf_sim(c,children[i])>=_cf_sim(c,children[j]):a.children.append(c)
        else:b.children.append(c)
    a.update();b.update()
    return a,b

def bitbirch_cf(X,diameter=0.65,branching=32,seed=DEFAULT_SEED,refine=True):
    """Binary CF-tree with threshold on 1-iSIM and optional reassignment refinement.

    Independent, documented BitBIRCH reconstruction; not a verified
    implementation of the Surendran/NAMI authors' exact BF refinement.
    """
    if not 0<=diameter<=1:raise ValueError('diameter must be in [0,1]')
    rng=np.random.default_rng(seed);root=_CFNode(True)
    def insert(node,x,idx):
        if node.leaf:
            if node.children:
                # Test ALL leaf entries for exact aggregate iSIM feasibility.
                sims=np.array([_cf_sim(c,_CFEntry(x,idx)) for c in node.children])
                for j in np.argsort(-sims):
                    e=node.children[j]
                    if 1-isim_from_sums(e.s+x,e.n+1)<=diameter+1e-12:
                        e.absorb(x,idx);node.update();return _cf_split(node,branching)
            node.children.append(_CFEntry(x,idx));node.update()
            return _cf_split(node,branching)
        # Route down the most similar child; update its CF afterwards.
        t=int(np.argmax([_cf_sim(c,_CFEntry(x,idx)) for c in node.children]))
        spl=insert(node.children[t],x,idx)
        if spl is not None:node.children[t:t+1]=list(spl)
        node.update()
        return _cf_split(node,branching)
    for it,idx in enumerate(rng.permutation(len(X))):
        spl=insert(root,X[idx].astype(np.float64),idx)
        if spl is not None:
            nr=_CFNode(False);nr.children=list(spl);nr.update();root=nr
        if (it+1)%2000==0:print(f'  CF-tree inserted {it+1}/{len(X)}',flush=True)
    def leaves(n):
        if n.leaf:return n.children
        out=[]
        for ch in n.children:out.extend(leaves(ch))
        return out
    entries=leaves(root)
    labs=np.full(len(X),-1,dtype=np.int32)
    for c,e in enumerate(entries):labs[e.members]=c
    if refine and len(entries)>1:
        # Conservative, exact-threshold reassignment pass; no forced assignments.
        # Never empty a singleton cluster merely to create a different partition.
        sums=np.stack([e.s for e in entries]);ns=np.array([e.n for e in entries])
        for idx in rng.permutation(len(X)):
            old=int(labs[idx]);x=X[idx].astype(np.float64)
            if ns[old]<=1:continue
            center=sums/np.maximum(ns[:,None],1)
            dot=center@x
            sim=dot/(center.sum(axis=1)+x.sum()-dot+1e-12)
            for j in np.argsort(-sim)[:min(8,len(entries))]:
                if j==old:break
                if 1-isim_from_sums(sums[j]+x,ns[j]+1)<=diameter+1e-12:
                    sums[old]-=x;ns[old]-=1;sums[j]+=x;ns[j]+=1;labs[idx]=j;break
        _,labs=np.unique(labs,return_inverse=True)
    return labs.astype(np.int32)

def summarize_partition(labels,X,sc,method):
    t=cluster_metrics(labels,X,sc,method)
    v=t[t.n_mol>=2]
    return dict(method=method,n_clusters=len(t),n_singletons=int((t.n_mol==1).sum()),
                median_cluster_size=float(t.n_mol.median()),
                median_iSIM=float(v.iSIM.median()) if len(v) else np.nan,
                molecule_weighted_iSIM=float(np.average(v.iSIM,weights=v.n_mol)) if len(v) else np.nan)

def local_summary(t):
    if t.empty:return pd.DataFrame()
    return t.groupby(['clustering','method','k']).apply(lambda z:pd.Series({
        'eligible_clusters':len(z),'eligible_molecules':int(z.n_mol.sum()),
        'mean_cluster_PNN':float(z.P_NN.mean()),
        'molecule_weighted_PNN':float(np.average(z.P_NN,weights=z.n_mol)),
        'median_cluster_PNN':float(z.P_NN.median())})).reset_index()

def plot_local_summary(t,path):
    if t.empty:return
    fig,ax=plt.subplots(figsize=(9,5))
    for (c,m),g in t.groupby(['clustering','method']):
        ax.plot(g.k,g.molecule_weighted_PNN,'o-',label=f'{c} / {m}')
    ax.set(xlabel='k (neighbors within each cluster)',ylabel='Molecule-weighted local P_NN@k',ylim=(0,1))
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(path,dpi=250);plt.close(fig)


# =============================================================================
# FULL FIGURE SUITE: retain original iSIM figures AND add BitBIRCH
# =============================================================================
def plot_cluster_size_distribution(tables, out):
    names=list(tables)
    fig, axes=plt.subplots(len(names),1,figsize=(15,3.5*len(names)),squeeze=False)
    for ax,name in zip(axes[:,0],names):
        t=tables[name].sort_values('cluster')
        ax.bar(np.arange(len(t)),t.n_mol.to_numpy(),width=1,color='#377bb7')
        ax.set(title=f'{name}: cluster sizes (n={len(t):,} clusters)',xlabel='Cluster (sorted by cluster ID)',ylabel='Molecules per cluster')
        ax.text(.99,.94,f'Singletons: {(t.n_mol==1).sum():,}  |  Largest: {t.n_mol.max():,}',
                ha='right',va='top',transform=ax.transAxes,fontsize=9)
    fig.tight_layout();fig.savefig(out,dpi=230,bbox_inches='tight');plt.close(fig)

def plot_top_full(tables,out,top=20):
    names=list(tables)
    fig,axes=plt.subplots(len(names),1,figsize=(15,4.1*len(names)),squeeze=False)
    for ax,name in zip(axes[:,0],names):
        t=tables[name].sort_values('n_mol',ascending=False).head(top)
        x=np.arange(len(t));w=.38
        b=ax.bar(x-w/2,t.n_mol,width=w,label='Num. molecules',color='#287db7')
        ax.bar(x+w/2,t.n_scaffolds,width=w,label='Num. unique Murcko scaffolds',color='#f08232')
        for r,n in zip(b,t.n_mol):
            ax.annotate(str(int(n)),(r.get_x()+r.get_width()/2,r.get_height()),ha='center',va='bottom',fontsize=7,fontweight='bold',color='#287db7')
        ax.set_xticks(x,t.cluster.astype(str),rotation=90,fontsize=8)
        ax.set_ylabel('Count');ax.set_title(f'{name}: top {len(t)} largest clusters',loc='left',fontweight='bold')
        ax2=ax.twinx();ax2.plot(x,t.iSIM,'o-',color='#159a37',lw=1.4,markersize=4)
        ax2.set_ylim(0,1.05);ax2.set_ylabel('Aggregate Tanimoto iSIM',color='#159a37')
        ax.legend(loc='upper right',fontsize=8)
    fig.tight_layout();fig.savefig(out,dpi=240,bbox_inches='tight');plt.close(fig)

def _plot_scatter(ax,xy,labels,group=None,show_legend=False,noise=False):
    if group is not None:
        colors={'ChEMBL':'#64bc6d','DrugCentral':'#ffa45b','Approved':'#4d93c7','CM':'#e94c46','AIM':'#a35cad'}
        for name in ['ChEMBL','DrugCentral','Approved','CM','AIM']:
            mask=np.asarray(group)==name
            if mask.any():ax.scatter(xy[mask,0],xy[mask,1],s=7,c=colors[name],alpha=.68,label=name,rasterized=True,linewidths=0)
        if show_legend:ax.legend(loc='upper right',fontsize=7,markerscale=1.5)
    else:
        lab=np.asarray(labels)
        if noise:
            mask=lab==-1
            if mask.any():ax.scatter(xy[mask,0],xy[mask,1],s=4,c='#cccccc',alpha=.5,label=f'Noise ({mask.sum():,})',rasterized=True)
            good=~mask
        else:good=np.ones(len(lab),dtype=bool)
        ax.scatter(xy[good,0],xy[good,1],s=6,c=np.mod(lab[good]*.61803398875,1),cmap='tab20',alpha=.7,rasterized=True,linewidths=0)
        if noise and np.any(lab==-1):ax.legend(loc='upper right',fontsize=8)
    ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():sp.set_visible(False)

def plot_umap_controls(xy_std,xy_norm,groups,out,fingerprint="ECFP4"):
    fig,axes=plt.subplots(1,2,figsize=(17,7))
    for ax,xy,name in zip(axes,[xy_std,xy_norm],[f'UMAP (raw {fingerprint})',f'UMAP (L2-normalized {fingerprint})']):
        _plot_scatter(ax,xy,None,group=groups,show_legend=True);ax.set_title(name,fontweight='bold')
    fig.suptitle('Control maps: standard vs L2-normalized',fontweight='bold')
    fig.tight_layout();fig.savefig(out,dpi=220,bbox_inches='tight');plt.close(fig)

def plot_partition_maps(xy,parts,out):
    fig,axes=plt.subplots(1,len(parts),figsize=(7*len(parts),6),squeeze=False)
    for ax,(name,lab) in zip(axes[0],parts.items()):
        _plot_scatter(ax,xy,lab,noise=(name.startswith('DBSCAN')))
        ax.set_title(f'{name}: {len(np.unique(lab[lab>=0])):,} clusters',fontsize=12)
    fig.suptitle('Partitions on the same global UMAP projection (colors repeat)',fontsize=14)
    fig.tight_layout();fig.savefig(out,dpi=220,bbox_inches='tight');plt.close(fig)

def plot_umap_cluster_labels(xy,labels,out,top=20):
    fig,ax=plt.subplots(figsize=(12,9))
    _plot_scatter(ax,xy,labels)
    cnt=pd.Series(labels).value_counts().head(top)
    for lab in cnt.index:
        pt=np.median(xy[labels==lab],axis=0)
        ax.annotate(str(lab),pt,fontsize=8,fontweight='bold',ha='center',color='black')
    ax.set_title(f'Global UMAP colored by clusters (top {top} labeled)')
    fig.tight_layout();fig.savefig(out,dpi=230,bbox_inches='tight');plt.close(fig)

def make_pac_display(local_xy,labels,global_xy):
    # A display-only composite, anchored at each cluster's global UMAP median.
    # This is NOT a global PAC metric embedding.
    out=np.full_like(global_xy,np.nan,dtype=np.float32)
    extent=np.percentile(np.linalg.norm(global_xy-np.median(global_xy,axis=0),axis=1),85)
    scale=max(float(extent)*.015,1e-5)
    for lab in np.unique(labels):
        idx=np.flatnonzero(labels==lab)
        center=np.median(global_xy[idx],axis=0)
        z=local_xy[idx].copy()
        good=np.isfinite(z).all(axis=1)
        if not good.any():out[idx]=center;continue
        z[~good]=0
        z-=np.median(z,axis=0)
        radius=np.percentile(np.linalg.norm(z,axis=1),90)
        z=z/max(float(radius),1e-7)*scale*min(2,np.sqrt(len(idx)))
        out[idx]=center+z
    return out

def plot_pac_display(xy,labels,out,top=20,labeled=False):
    fig,ax=plt.subplots(figsize=(11,9))
    _plot_scatter(ax,xy,labels)
    if labeled:
        for lab in pd.Series(labels).value_counts().head(top).index:
            pt=np.median(xy[labels==lab],axis=0)
            ax.annotate(str(lab),pt,fontsize=8,fontweight='bold',ha='center')
    ax.set_title('PAC-PCA local projections: display-only composite' + (' (largest clusters labeled)' if labeled else ''))
    ax.text(.5,-.035,'Local cluster projections positioned at global UMAP anchors; intercluster distances are NOT interpretable',
            transform=ax.transAxes,ha='center',fontsize=8,color='#666666')
    fig.tight_layout();fig.savefig(out,dpi=230,bbox_inches='tight');plt.close(fig)

def plot_top_side_by_side(tables,out,top=20):
    names=list(tables)
    fig,axes=plt.subplots(1,len(names),figsize=(6*len(names),5),squeeze=False)
    for ax,name in zip(axes[0],names):
        t=tables[name].sort_values('n_mol',ascending=False).head(top)
        x=np.arange(len(t));w=.4
        bars=ax.bar(x-w/2,t.n_mol,width=w,color='#4677ac',label='Molecules')
        ax.bar(x+w/2,t.n_scaffolds,width=w,color='#00cfd2',label='Murcko scaffolds')
        # Display the exact compound count above every blue bar.
        ax.set_ylim(0, max(1.0, float(t.n_mol.max())*1.18))
        for bar, n in zip(bars, t.n_mol):
            ax.annotate(str(int(n)),
                        xy=(bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=7,
                        fontweight='bold', color='#287db7', clip_on=False)
        ax2=ax.twinx();ax2.plot(x,t.iSIM,'o-',color='green',lw=1,markersize=3)
        ax2.set_ylim(0,1);ax2.set_ylabel('iSIM',color='green')
        ax.set_xticks(x,t.cluster.astype(str),rotation=90,fontsize=7)
        ax.set_title(name);ax.set_ylabel('Count')
        ax.legend(fontsize=7)
    fig.suptitle('Largest clusters per method; DBSCAN noise excluded')
    fig.tight_layout();fig.savefig(out,dpi=220,bbox_inches='tight');plt.close(fig)

def save_cluster_sizes_and_assignments(assign,parts,out):
    for name,lab in parts.items():
        slug=re.sub('[^a-z0-9]+','_',name.lower()).strip('_')
        tmp=assign[['row_index','set','group','name','smiles','inchikey']].copy()
        tmp['cluster_id']=lab
        tmp['cluster_size']=pd.Series(lab).map(pd.Series(lab).value_counts()).to_numpy()
        tmp.to_csv(out/f'cluster_members_{slug}.csv',index=False)
        pd.Series(lab).value_counts().rename_axis('cluster_id').reset_index(name='n_molecules').to_csv(
            out/f'cluster_sizes_{slug}.csv',index=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fingerprints',default='ECFP4,RDKit-FP,MACCS,Morgan_count',help='Comma-separated fingerprints')
    ap.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--out',type=Path,default=result_root("4"))
    ap.add_argument('--bitbirch-diameter',type=float,default=.35)
    ap.add_argument('--isim-threshold',type=float,default=.65)
    ap.add_argument('--branching',type=int,default=32)
    ap.add_argument('--candidates',type=int,default=8)
    ap.add_argument('--seeds',type=int,nargs=3,default=SEEDS)
    ap.add_argument('--fingerprint-thresholds',default='',help='Optional comma-separated FP=similarity overrides, applied to both clustering methods')
    ap.add_argument('--ks',default='5,10,20')
    ap.add_argument('--min-umap',type=int,default=6)
    ap.add_argument('--no-umap',action='store_true')
    ap.add_argument('--strict-counts',action='store_true')
    ap.add_argument('--skip-controls',action='store_true')
    ap.add_argument('--top',type=int,default=20)
    ap.add_argument('--kmeans-minibatch',action='store_true',help='Use approximate MiniBatchKMeans for large K (faster; label accordingly)')
    args=ap.parse_args()
    args.out = args.out.resolve()
    if len(set(args.seeds)) != 3 or any(v<0 or v>2**32-1 for v in args.seeds): ap.error('Three distinct uint32 seeds required')
    args.seed=args.seeds[0]
    try:
        overrides=dict((k,float(v)) for k,v in (item.split('=',1) for item in args.fingerprint_thresholds.split(',') if item))
        if set(overrides)-{'ECFP4','RDKit-FP','MACCS','Morgan_count'} or any(not 0<v<=1 for v in overrides.values()): raise ValueError()
    except ValueError: ap.error('Invalid fingerprint thresholds; use ECFP4=0.4,MACCS=0.65')
    if not 0<=args.bitbirch_diameter<1 or not 0<args.isim_threshold<=1:ap.error('Invalid diameter/threshold')
    if args.branching<2 or args.candidates<1:ap.error('Invalid branching/candidates')
    ks=tuple(sorted({int(v) for v in args.ks.split(',')}))
    if not ks or min(ks)<1:ap.error('ks must be positive')
    args.out.mkdir(parents=True,exist_ok=True)
    dataset_dir=args.out/'01 - dataset'; dataset_dir.mkdir(exist_ok=True)
    df=curate(args.data_dir,dataset_dir,args.strict_counts)
    from copy import copy
    root=args.out
    names=list(dict.fromkeys(x.strip() for x in args.fingerprints.split(',') if x.strip()))
    if not names or set(names)-{'ECFP4','RDKit-FP','MACCS','Morgan_count'}: ap.error('Invalid fingerprints')
    outputs={}
    for fp in names:
        run=copy(args); run.out=root/'02 - fingerprints'/fp
        if fp in overrides:
            run.bitbirch_diameter=1-overrides[fp]; run.isim_threshold=overrides[fp]
        run.out.mkdir(parents=True,exist_ok=True)
        run_fingerprint(df,run,ks,fp)
        outputs[fp]=run.out
    cross_fingerprint(outputs,root)

def result_path(root, filename):
    if filename.startswith('pac_'): category='02 - local projections'
    elif filename.startswith(('independent_', 'dbscan_', 'cluster_metrics_controls')): category='03 - controls'
    elif filename.startswith(('partition_', 'order_', 'group_')): category='04 - validation'
    elif filename.endswith('.json'): category='05 - execution'
    else: category='01 - clustering'
    directory=root/category
    directory.mkdir(parents=True,exist_ok=True)
    return directory/filename

def run_fingerprint(df,args,ks,fingerprint):
    fdir=args.out/'figures'; fdir.mkdir(exist_ok=True)
    raw,sc=features(df,fingerprint)
    X=binary_encoding(raw,fingerprint)
    print(f'{fingerprint}: clustering={X.shape}; projection={raw.shape}',flush=True)
    if np.any(X.sum(axis=1)==0):
        print('Zero fingerprints: isolated as singletons in BitBIRCH',flush=True)
    print('BitBIRCH-Lean clustering...',flush=True)
    b=official_bitbirch(X,1-args.bitbirch_diameter,args.branching,args.seed)
    b_source='bblean, diameter merge criterion'
    print('Greedy iSIM clustering...',flush=True)
    i=greedy_diameter_isim(X,args.isim_threshold,args.seed,args.candidates)
    partitions={'BitBIRCH':b,'iSIM-greedy':i}
    all_metrics=[];all_local=[];all_summaries=[]
    assign=df[['row_index','set','group','name','smiles','inchikey']].copy()
    do_umap=not args.no_umap and UMAP is not None
    if not args.no_umap and UMAP is None:raise ImportError('Install umap-learn for the complete analysis')
    for name,labs in partitions.items():
        print(f'{name}: {len(np.unique(labs))} clusters; local projections...',flush=True)
        assign['cluster_'+name]=labs
        all_metrics.append(cluster_metrics(labs,X,sc,name))
        all_summaries.append(summarize_partition(labs,X,sc,name))
        xy,xyu,t=local_projection(X,labs,ks,args.seed,do_umap,args.min_umap,raw)
        assign[name+'_pac_pca_1']=xy[:,0];assign[name+'_pac_pca_2']=xy[:,1]
        assign[name+'_pac_umap_1']=xyu[:,0];assign[name+'_pac_umap_2']=xyu[:,1]
        if len(t):t.insert(0,'clustering',name);all_local.append(t)
    pd.concat(all_metrics,ignore_index=True).to_csv(result_path(args.out,'cluster_metrics_all.csv'),index=False)
    figure_tables={name:tab for name,tab in zip(partitions,all_metrics)}
    plot_cluster_size_distribution(figure_tables,fdir/'fig_cluster_sizes.png')
    plot_top_full(figure_tables,fdir/'fig_cluster_metrics_BitBIRCH_iSIM.png',args.top)
    save_cluster_sizes_and_assignments(assign,partitions,result_path(args.out,"cluster_sizes.csv").parent)
    pd.DataFrame(all_summaries).to_csv(result_path(args.out,'cluster_summary.csv'),index=False)
    loc=pd.concat(all_local,ignore_index=True) if all_local else pd.DataFrame()
    if not loc.empty:
        loc['fingerprint']=fingerprint;loc['seed']=args.seed
        loc['P_random']=loc.k/loc.n_candidates
        loc['P_NN_excess']=loc.P_NN-loc.P_random
        loc['P_NN_adjusted']=loc.P_NN_excess/(1-loc.P_random).replace(0,np.nan)
        loc['trivial_neighborhood']=loc.n_candidates==loc.k
        keys=['clustering','cluster','k','reference_metric','evaluation']
        mm=loc.groupby(keys).filter(lambda g:set(g.method)=={'PAC-PCA','PAC-UMAP'})
        rows=[]
        for label,t in [('all',mm),('nontrivial',mm[mm.n_candidates>mm.k]),('2k',mm[mm.n_candidates>=2*mm.k]),('3k',mm[mm.n_candidates>=3*mm.k])]:
            for key,g in t.groupby(['clustering','method','k','reference_metric','evaluation']):
                row=dict(zip(['clustering','method','k','reference_metric','evaluation'],key),subset=label,fingerprint=fingerprint,n_clusters=len(g),n_queries=int(g.n_queries.sum()),n_molecules=int(g.n_mol.sum()))
                for c in ['P_NN','P_random','P_NN_excess','P_NN_adjusted']:
                    valid=g[c].notna();row[c]=np.average(g.loc[valid,c],weights=g.loc[valid,'n_queries']) if valid.any() else np.nan
                rows.append(row)
        pd.DataFrame(rows).to_csv(result_path(args.out,'pac_random_baseline_sensitivity.csv'),index=False)
    loc.to_csv(result_path(args.out,'pac_local_neighborhood_metrics.csv'),index=False)
    if not loc.empty:
        keys=['clustering','cluster','k','reference_metric','evaluation']
        matched=loc.groupby(keys).filter(lambda g: set(g.method)=={'PAC-PCA','PAC-UMAP'})
        matched.to_csv(result_path(args.out,'pac_matched_metrics.csv'),index=False)
        def extended_summary(t):
            rows=[]
            for key,g in t.groupby(['clustering','method','k','reference_metric','evaluation']):
                rows.append(dict(zip(['clustering','method','k','reference_metric','evaluation'],key),eligible_clusters=len(g),eligible_molecules=int(g.n_mol.sum()),evaluated_queries=int(g.n_queries.sum()),molecule_weighted_PNN=float(np.average(g.P_NN,weights=g.n_queries))))
            return pd.DataFrame(rows)
        ext=extended_summary(matched); ext.to_csv(result_path(args.out,'pac_matched_summary.csv'),index=False)
        if not ext.empty:
            for (metric,ev),g in ext.groupby(['reference_metric','evaluation']):
                plot_local_summary(g,fdir/f'pac_matched_{metric}_{ev}.png')
        loc=loc[(loc.reference_metric=='Euclidean')&(loc.evaluation=='in_sample')]
    sm=local_summary(loc);sm.to_csv(result_path(args.out,'pac_local_neighborhood_summary.csv'),index=False)
    plot_local_summary(sm,fdir/'pac_local_PNN_comparison.png')
    from sklearn.metrics import normalized_mutual_info_score
    independent=bitbirch_cf(X,args.bitbirch_diameter,args.branching,args.seed,refine=False)
    pd.DataFrame([summarize_partition(independent,X,sc,'Independent CF tree')]).to_csv(result_path(args.out,'independent_cf_summary.csv'),index=False)
    pd.DataFrame([dict(comparison='Official vs independent CF tree',ARI=adjusted_rand_score(b,independent),NMI=normalized_mutual_info_score(b,independent)),dict(comparison='Official vs iSIM-greedy',ARI=adjusted_rand_score(b,i),NMI=normalized_mutual_info_score(b,i))]).to_csv(result_path(args.out,'partition_agreement.csv'),index=False)
    pd.DataFrame({'row_index':df.row_index,'cluster':independent}).to_csv(result_path(args.out,'independent_cf_assignments.csv'),index=False)
    audit=[]
    for name,labs in {**partitions,'Independent CF tree':independent}.items():
        t=cluster_metrics(labs,X,sc,name);v=t.loc[t.n_mol>1,'iSIM']; threshold=args.isim_threshold if name=='iSIM-greedy' else 1-args.bitbirch_diameter
        audit.append(dict(fingerprint=fingerprint,method=name,seed=args.seed,N=len(df),unique_structures=df.inchikey.nunique(),clusters=len(t),singleton=int((t.n_mol==1).sum()),min_iSIM=v.min(),median_iSIM=v.median(),max_iSIM=v.max(),below_threshold=int((v<threshold-1e-12).sum()),undefined=int(v.isna().sum()),threshold=threshold))
    pd.DataFrame(audit).to_csv(result_path(args.out,'partition_threshold_audit.csv'),index=False)
    occupancy=[]
    for name,labs in partitions.items():
        for group in df.group.unique():
            ix=np.flatnonzero(df.group.to_numpy()==group)
            sizes=pd.Series(labs).value_counts()
            row=dict(method=name,group=group,n_molecules=len(ix),occupied_clusters=len(np.unique(labs[ix])),singleton_count=int(sum(sizes[c]==1 for c in labs[ix])))
            for other in df.group.unique():
                if other!=group:row['sharing_'+str(other)]=int(np.isin(labs[ix],labs[df.group.to_numpy()==other]).sum())
            occupancy.append(row)
    pd.DataFrame(occupancy).to_csv(result_path(args.out,'group_cluster_occupancy.csv'),index=False)
    stab=[]
    for seed in args.seeds:
        br=b if seed==args.seed else official_bitbirch(X,1-args.bitbirch_diameter,args.branching,seed)
        ir=i if seed==args.seed else greedy_diameter_isim(X,args.isim_threshold,seed,args.candidates)
        stab.append(dict(method='BitBIRCH',seed=seed,ARI_to_base=adjusted_rand_score(b,br),n_clusters=len(np.unique(br))))
        stab.append(dict(method='iSIM-greedy',seed=seed,ARI_to_base=adjusted_rand_score(i,ir),n_clusters=len(np.unique(ir))))
    pd.DataFrame(stab).to_csv(result_path(args.out,'order_stability.csv'),index=False)
    if do_umap and not args.skip_controls:
        print('Global UMAP post-projection controls...',flush=True)
        Xf=raw.astype(np.float32);Xn=Xf/np.maximum(np.linalg.norm(Xf,axis=1,keepdims=True),1e-12)
        global_xy=UMAP(n_neighbors=15,min_dist=.1,metric='euclidean',random_state=args.seed).fit_transform(Xn)
        global_xy_std=UMAP(n_neighbors=15,min_dist=.1,metric='euclidean',random_state=args.seed).fit_transform(Xf)
        plot_umap_controls(global_xy_std,global_xy,df.group.to_numpy(),fdir/'fig_control_maps.png',fingerprint)
        assign['global_umap_1']=global_xy[:,0];assign['global_umap_2']=global_xy[:,1]
        n=len(X);k=min(len(np.unique(b)),max(1,n//2))
        if args.kmeans_minibatch:
            km=MiniBatchKMeans(n_clusters=k,n_init=3,batch_size=2048,random_state=args.seed).fit_predict(global_xy)
            km_name='MiniBatchKMeans on UMAP'
        else:
            print(f'KMeans fitting k={k}; this can be slow...',flush=True)
            km=KMeans(n_clusters=k,n_init=10,random_state=args.seed).fit_predict(global_xy)
            km_name='K-means on UMAP'
        rank=min(5,n-1);dd=cKDTree(global_xy).query(global_xy,k=rank+1)[0][:,rank]
        eps=float(np.median(dd[dd>0])) if np.any(dd>0) else 1e-6
        db=DBSCAN(eps=eps,min_samples=5).fit_predict(global_xy)
        assign['cluster_kmeans_UMAP']=km;assign['cluster_dbscan_UMAP']=db
        controls={'iSIM-greedy':all_metrics[1], 'BitBIRCH':all_metrics[0],
                  km_name:cluster_metrics(km,X,sc,km_name),
                  'DBSCAN on UMAP':cluster_metrics(db,X,sc,'DBSCAN on UMAP')}
        plot_top_full(controls,fdir/'fig_cluster_metrics_surendran.png',args.top)
        plot_top_side_by_side(controls,fdir/'fig_pac_controls.png',args.top)
        plot_partition_maps(global_xy,{'Leader-iSIM':i,'BitBIRCH':b,km_name:km,'DBSCAN on UMAP':db},fdir/'fig_cluster_maps.png')
        plot_umap_cluster_labels(global_xy,i,fdir/'fig_umap_labeled.png',args.top)
        plot_umap_cluster_labels(global_xy,b,fdir/'fig_umap_bitbirch_labeled.png',args.top)
        for label_name,labels in [('leader_isim',i),('bitbirch',b)]:
            cols=assign[[('iSIM-greedy' if label_name=='leader_isim' else 'BitBIRCH')+'_pac_pca_1',
                         ('iSIM-greedy' if label_name=='leader_isim' else 'BitBIRCH')+'_pac_pca_2']].to_numpy()
            display=make_pac_display(cols,labels,global_xy)
            assign[label_name+'_pac_display_x']=display[:,0]
            assign[label_name+'_pac_display_y']=display[:,1]
            plot_pac_display(display,labels,fdir/f'fig_pac_map_{label_name}.png',args.top)
            plot_pac_display(display,labels,fdir/f'fig_pac_map_{label_name}_labeled.png',args.top,labeled=True)
        # Original filenames retained for backwards compatibility
        plot_pac_display(assign[['leader_isim_pac_display_x','leader_isim_pac_display_y']].to_numpy(),i,fdir/'fig_pac_map.png',args.top)
        plot_pac_display(assign[['leader_isim_pac_display_x','leader_isim_pac_display_y']].to_numpy(),i,fdir/'fig_pac_map_labeled.png',args.top,labeled=True)
        save_cluster_sizes_and_assignments(assign,{'K-means on UMAP':km,'DBSCAN on UMAP':db},result_path(args.out,'dbscan_noise_summary.csv').parent)
        plot_top_full(controls,fdir/'fig_cluster_comparison.png',args.top)
        pd.concat(controls.values(),ignore_index=True).to_csv(result_path(args.out,'cluster_metrics_controls.csv'),index=False)
        pd.DataFrame([dict(n_noise=int((db==-1).sum()),noise_fraction=float(np.mean(db==-1)),eps=eps,min_samples=5)]).to_csv(
            result_path(args.out,'dbscan_noise_summary.csv'),index=False)
    assign.to_csv(result_path(args.out,'pac_coordinates_and_assignments.csv'),index=False)
    if not do_umap or args.skip_controls:
        print('NOTE: UMAP/control/PAC-composite figure suite requires umap-learn and controls enabled.',flush=True)
    import hashlib, importlib.metadata, inspect
    import bblean as official_module
    provenance=dict(source_file_sha256=hashlib.sha256(Path(inspect.getfile(official_module)).read_bytes()).hexdigest())
    try: provenance['distribution_version']=importlib.metadata.version('bblean')
    except importlib.metadata.PackageNotFoundError: pass
    meta=dict(fingerprint=fingerprint,clustering_dimensions=X.shape[1],projection_dimensions=raw.shape[1],count_clip=8 if fingerprint=='Morgan_count' else None,official_provenance=provenance,n_molecules=len(df),curation='Step1 standardization; full InChIKey; DrugCentral overlap removed only',
        bitbirch_source=b_source,bitbirch_diameter=args.bitbirch_diameter,
        bitbirch_criterion='Official diameter mode: aggregate iSIM >= 1 - diameter',
        isim_source='greedy centroid candidate selection + aggregate iSIM threshold',
        isim_threshold=args.isim_threshold,branching=args.branching,candidates=args.candidates,
        seed=args.seed,seeds=list(args.seeds),ks=ks,local_projections='Independent PCA/UMAP per cluster; no global PAC distance claims',
        evaluation='Within-cluster Euclidean and Tanimoto P_NN; matched clusters; internal held-out projection conditional on full-data clustering; not external validation',
        figure_note='PAC composite plots are visualization only; global distances cannot be inferred',
        important='BitBIRCH-Lean diameter mode; no claim of BF refinement or exact reproduction; held-out projections conditional on full-data partition')
    (result_path(args.out,'run_parameters.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('Done:',args.out.resolve(),flush=True)

def cross_fingerprint(outputs,root):
    from itertools import combinations
    from sklearn.metrics import normalized_mutual_info_score
    od=root/'03 - cross fingerprint'; od.mkdir(exist_ok=True)
    tables={}; summaries=[]; occupancy=[]; pac=[]; rows=[]
    for fp,path in outputs.items():
        tables[fp]=pd.read_csv(result_path(path,'pac_coordinates_and_assignments.csv'))
        for filename,collection in [('cluster_summary.csv',summaries),('group_cluster_occupancy.csv',occupancy),('pac_matched_summary.csv',pac)]:
            f=result_path(path,filename)
            if f.exists() and f.stat().st_size>1:
                t=pd.read_csv(f); t.insert(0,'fingerprint',fp); collection.append(t)
    for a,b in combinations(tables,2):
        x=tables[a]; y=tables[b]
        if not x[['row_index','inchikey']].equals(y[['row_index','inchikey']]): raise ValueError('Fingerprint molecule alignment mismatch')
        for method in ['BitBIRCH','iSIM-greedy','kmeans_UMAP','dbscan_UMAP']:
            col='cluster_'+method
            if col not in x or col not in y: continue
            mask=(x[col]>=0)&(y[col]>=0)
            if mask.sum()<2: continue
            rows.append(dict(fingerprint_a=a,fingerprint_b=b,method=method,n_common_assigned=int(mask.sum()),ARI=adjusted_rand_score(x.loc[mask,col],y.loc[mask,col]),NMI=normalized_mutual_info_score(x.loc[mask,col],y.loc[mask,col])))
    pd.DataFrame(rows).to_csv(od/'cross_fingerprint_partition_agreement.csv',index=False)
    for collection,name in [(summaries,'cross_fingerprint_cluster_summary'),(occupancy,'cross_fingerprint_group_occupancy'),(pac,'cross_fingerprint_pac_matched')]:
        if collection: pd.concat(collection,ignore_index=True).to_csv(od/(name+'.csv'),index=False)
    if summaries:
        t=pd.concat(summaries); fig,axes=plt.subplots(1,2,figsize=(12,5))
        for ax,col in zip(axes,['n_clusters','molecule_weighted_iSIM']):
            t.pivot(index='fingerprint',columns='method',values=col).plot.bar(ax=ax,rot=20); ax.set_ylabel(col)
        fig.tight_layout();fig.savefig(od/'cross_fingerprint_clustering.png',dpi=250);plt.close(fig)
    if pac:
        t=pd.concat(pac); t=t[(t.k==20)&(t.evaluation=='in_sample')&(t.reference_metric=='Tanimoto')]
        if len(t):
            t=t.assign(protocol=t.clustering+' / '+t.method); fig,ax=plt.subplots(figsize=(11,5));t.pivot(index='fingerprint',columns='protocol',values='molecule_weighted_PNN').plot.bar(ax=ax,rot=20);ax.set_ylabel('Matched local Tanimoto P_NN@20');ax.set_ylim(0,1);fig.tight_layout();fig.savefig(od/'cross_fingerprint_PNN20.png',dpi=250);plt.close(fig)

if __name__=='__main__':main()
