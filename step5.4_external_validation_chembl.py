#!/usr/bin/env python3
"""External structural evaluation of DCNS; no chronological benchmark."""
from step0d_result_layout import result_file, result_root
from step0c_pipeline_config import DEFAULT_SEED, repeated_seeds
import argparse, json, time, hashlib, re, datetime
from scipy.stats import rankdata, mannwhitneyu
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['image.cmap']='viridis'
# Explicit missing-data color for heatmaps.
for _cmap_name in ('viridis','RdBu_r'):
    _cm=matplotlib.colormaps[_cmap_name].copy();_cm.set_bad('#dddddd')
    matplotlib.colormaps.register(_cm,name=_cmap_name+'_missing',force=True)

FP_NAMES=['ECFP4','RDKit','MACCS','Morgan_counts']
TARGETS={'HCV_NS3_NS4A':'CHEMBL2095231','Influenza_A_NA':'DISCOVER_INFLUENZA_NA','SARS_CoV2_Mpro':'CHEMBL4523582','Human_HMGCR':'CHEMBL402','Human_DPP4':'CHEMBL284','Human_ACE':'CHEMBL1808','Human_MAPK14':'CHEMBL260','Human_JAK1':'CHEMBL2835','MTB_InhA':'CHEMBL1849','Human_CA2':'CHEMBL205','MTB_CA2':'CHEMBL6068'}
GROUPS = {
    'HCV_NS3_NS4A': 'A', 'Influenza_A_NA': 'A', 'SARS_CoV2_Mpro': 'A',
    'Human_HMGCR': 'B', 'Human_DPP4': 'B', 'Human_ACE': 'B',
    'Human_MAPK14': 'B', 'Human_JAK1': 'B', 'Human_CA2': 'B',
    'MTB_InhA': 'C', 'MTB_CA2': 'C',
}
MPro=r'(?i)\b(?:mpro|3clpro|3cl[ -]?pro(?:tease)?|main protease|nsp5|3c[ -]?like protease)\b'

API='https://www.ebi.ac.uk/chembl/api/data/'
GEN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
CHOOSER=rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
UNCHARGER=rdMolStandardize.Uncharger()

def get(url,params=None):
    for i in range(5):
        try:
            r=requests.get(url,params=params,timeout=90);r.raise_for_status();return r.json()
        except requests.RequestException:
            if i==4: raise
            time.sleep(2**i)

def download_activities(target_id, endpoint):
    for limit in (100, 25, 10):
        rows = []
        url = API + 'activity.json'
        params = {'target_chembl_id': target_id, 'standard_type': endpoint, 'limit': limit}
        try:
            while url:
                obj = get(url, params)
                rows.extend(obj['activities'])
                params = None
                nxt = obj['page_meta']['next']
                url = 'https://www.ebi.ac.uk' + nxt if nxt and nxt.startswith('/') else nxt
            return rows
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status not in (500, 502, 503, 504) or limit == 10:
                raise
            print(f'ChEMBL HTTP {status} for {target_id} {endpoint} (page size {limit}). '
                  'Retrying from the first page with a smaller page size.', flush=True)

def download(out,targets):
    folder=out/'00 - raw downloads';folder.mkdir(exist_ok=True)
    targets=dict(targets)
    if targets.get('Influenza_A_NA')=='DISCOVER_INFLUENZA_NA':
        url=API+'target.json'; params={'pref_name__iexact':'Neuraminidase','organism__icontains':'Influenza A','limit':1000}; found=[]
        while url:
            obj=get(url,params);params=None
            found.extend(t for t in obj['targets'] if t.get('target_type')=='SINGLE PROTEIN' and 'influenza a' in t.get('organism','').lower() and t.get('pref_name','').lower()=='neuraminidase')
            nxt=obj['page_meta']['next'];url=('https://www.ebi.ac.uk'+nxt if nxt and nxt.startswith('/') else nxt)
        ids=sorted({t['target_chembl_id'] for t in found})
        if not ids:raise RuntimeError('No Influenza A neuraminidase targets discovered; inspect ChEMBL API')
        targets['Influenza_A_NA']=ids
    if targets.get('MTB_CA2')=='DISCOVER_MTB_CA2':
        obj=get(API+'target.json',{'organism__icontains':'Mycobacterium tuberculosis','pref_name__icontains':'carbonic anhydrase','limit':1000})
        candidates=[t for t in obj['targets'] if re.search(r'(?:anhydrase\s+(?:2|II)\b|Rv3588c)',t.get('pref_name',''),re.I)]
        if len(candidates)!=1: raise RuntimeError('MTB CA2 target ambiguous; supply verified --targets-json: '+str([(t['target_chembl_id'],t['pref_name']) for t in obj['targets']]))
        targets['MTB_CA2']=candidates[0]['target_chembl_id']
    (folder/'target_ids.json').write_text(json.dumps(targets,indent=2))
    for label,tid in targets.items():
        ids=tid if isinstance(tid,list) else [tid];metadata=[]
        for ident in ids:
            meta=get(API+'target/'+ident+'.json');metadata.append(meta);print(label,ident,meta.get('pref_name'),meta.get('organism'),flush=True)
            if label=='MTB_CA2' and not any(c.get('accession')=='P9WPJ9' for c in meta.get('target_components',[])):
                raise ValueError('MTB_CA2 target accession mismatch: '+ident)
        (folder/(label+'_target.json')).write_text(json.dumps(metadata,indent=2))
        for endpoint in ('IC50','Ki'):
            rows = []
            for ident in ids:
                rows.extend(download_activities(ident, endpoint))
            destination = folder / (label + '_' + endpoint + '.csv')
            temporary = destination.with_suffix('.csv.tmp')
            pd.DataFrame(rows, columns=None if rows else [
                'canonical_smiles', 'standard_type', 'standard_units', 'standard_value',
                'standard_relation', 'target_chembl_id',
            ]).to_csv(temporary, index=False)
            temporary.replace(destination)
    return folder

def export_chembl_sqlite(database, out, targets):
    """Export the same raw input columns as the API path from a local ChEMBL release."""
    import sqlite3
    from contextlib import closing

    folder = out / '00 - raw ChEMBL SQLite'
    folder.mkdir(exist_ok=True)
    resolved = {}
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as con:
        for label, selection in targets.items():
            if selection == 'DISCOVER_INFLUENZA_NA':
                selection = [r[0] for r in con.execute("""
                    SELECT chembl_id FROM target_dictionary
                    WHERE pref_name = 'Neuraminidase' COLLATE NOCASE
                      AND organism LIKE '%Influenza A%' AND target_type = 'SINGLE PROTEIN'
                    ORDER BY chembl_id
                """)]
            if selection == 'DISCOVER_MTB_CA2':
                matches = con.execute("""
                    SELECT DISTINCT t.chembl_id FROM target_dictionary t
                    JOIN target_components tc ON tc.tid = t.tid
                    JOIN component_sequences cs ON cs.component_id = tc.component_id
                    WHERE cs.accession = ? AND t.target_type = 'SINGLE PROTEIN'
                    ORDER BY t.chembl_id
                """, ('P9WPJ9',)).fetchall()
                if len(matches) != 1:
                    raise ValueError(f'MTB_CA2 target discovery found {matches}; use --targets-json.')
                selection = matches[0][0]
            ids = selection if isinstance(selection, list) else [selection]
            if not ids:
                raise ValueError(f'No SQLite targets found for {label}.')
            metadata = []
            for target_id in ids:
                target = con.execute("""
                    SELECT tid, chembl_id, pref_name, organism, target_type
                    FROM target_dictionary WHERE chembl_id = ?
                """, (target_id,)).fetchone()
                if target is None:
                    raise ValueError(f'{label}: {target_id} is missing from {database.name}.')
                tid, chembl_id, pref_name, organism, target_type = target
                components = [
                    {'accession': row[0]} for row in con.execute("""
                        SELECT cs.accession FROM target_components tc
                        JOIN component_sequences cs ON cs.component_id = tc.component_id
                        WHERE tc.tid = ?
                    """, (tid,))
                ]
                if label == 'MTB_CA2' and {'accession': 'P9WPJ9'} not in components:
                    raise ValueError(f'MTB_CA2 target accession mismatch: {target_id}')
                metadata.append(dict(target_chembl_id=chembl_id, pref_name=pref_name,
                                     organism=organism, target_type=target_type,
                                     target_components=components))
                print(label, chembl_id, pref_name, organism, flush=True)
            resolved[label] = selection
            (folder / f'{label}_target.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
            placeholders = ','.join('?' for _ in ids)
            for endpoint in ('IC50', 'Ki'):
                rows = pd.read_sql_query(f"""
                    SELECT st.canonical_smiles, a.standard_type, a.standard_units,
                           a.standard_value, a.standard_relation, t.chembl_id AS target_chembl_id,
                           d.year AS document_year, d.chembl_id AS document_chembl_id,
                           m.chembl_id AS molecule_chembl_id, s.chembl_id AS assay_chembl_id,
                           s.assay_type, s.description AS assay_description, a.data_validity_comment
                    FROM target_dictionary t
                    JOIN assays s ON s.tid = t.tid
                    JOIN activities a ON a.assay_id = s.assay_id
                    LEFT JOIN compound_structures st ON st.molregno = a.molregno
                    LEFT JOIN molecule_dictionary m ON m.molregno = a.molregno
                    LEFT JOIN docs d ON d.doc_id = a.doc_id
                    WHERE t.chembl_id IN ({placeholders}) AND a.standard_type = ?
                    ORDER BY a.activity_id
                """, con, params=[*ids, endpoint])
                destination = folder / f'{label}_{endpoint}.csv'
                temporary = destination.with_suffix('.csv.tmp')
                rows.to_csv(temporary, index=False)
                temporary.replace(destination)
                print(f'{label} {endpoint}: {len(rows):,} raw records', flush=True)
    (folder / 'target_ids.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')
    return folder


def load_csvs(folder,out,args):
    rows=[];audit=[];cache={};missing=[]
    for target,tid in json.loads((folder/'target_ids.json').read_text()).items():
        for endpoint in ('IC50','Ki'):
            path=folder/(target+'_'+endpoint+'.csv')
            if not path.exists():missing.append(str(path));continue
            d=pd.read_csv(path,sep=',' if args.chembl_db is not None else None,engine='python',dtype=str,encoding='utf-8-sig');d.columns=[re.sub(r'[^a-z0-9]+','_',c.lower()).strip('_') for c in d.columns]
            d=d.rename(columns={'canonical_smiles':'smiles','document_year':'year','document_chembl_id':'document_id','target_chembl_id':'target_id','molecule_chembl_id':'molecule_id','assay_chembl_id':'assay_id'})
            required={'smiles','standard_type','standard_units','standard_value','standard_relation','target_id'}
            if not required<=set(d):raise ValueError(f'{path}: missing {required-set(d)}')
            n=len(d);d=d[d.target_id.isin(tid if isinstance(tid,list) else [tid])].copy();n_id=len(d)
            if n and not n_id:raise ValueError(f'{path}: no rows for {tid}')
            d=d[d.standard_type.str.upper().eq(endpoint.upper()) & d.standard_units.eq('nM') & d.standard_relation.eq('=') & pd.to_numeric(d.standard_value,errors='coerce').gt(0)].copy()
            if args.max_ic50 is not None:d=d[pd.to_numeric(d.standard_value)<=args.max_ic50]
            if args.binding_only and not d.empty:
                if 'assay_type' not in d:raise ValueError('Missing assay_type')
                d=d[d.assay_type.eq('B')]
            if 'data_validity_comment' in d:d=d[d.data_validity_comment.fillna('').str.strip().isin(['','Manually validated'])]
            if target=='SARS_CoV2_Mpro' and not d.empty:
                if 'assay_description' not in d:raise ValueError('Mpro requires assay_description')
                d=d[d.assay_description.fillna('').str.contains(MPro,regex=True) & ~d.assay_description.fillna('').str.contains(r'(?i)\b(?:plpro|papain.like protease|rdrp|nsp12)\b',regex=True)]
            if 'year' not in d:d['year']=np.nan
            d['year']=pd.to_numeric(d.year,errors='coerce')
            if args.resolve_years and 'document_id' in d:
                for doc in d.loc[d.year.isna(),'document_id'].dropna().unique():
                    if doc not in cache:
                        try:cache[doc]=get(API+'document/'+doc+'.json').get('year')
                        except requests.RequestException as exc:print(f'Year lookup failed: {doc}: {exc}',flush=True);cache[doc]=None
                d['year']=d.year.fillna(pd.to_numeric(d.document_id.map(cache),errors='coerce'))
            d['endpoint']=endpoint;d['target']=target;d['category']=GROUPS[target];rows.append(d);audit.append([target,endpoint,n,n_id,len(d),int(d.year.notna().sum())])
    pd.DataFrame(audit,columns=['target','endpoint','input_rows','matching_target','filtered_rows','dated_rows']).to_csv(result_file(out, '01 - dataset', 'input_audit.csv'),index=False)
    if missing:raise FileNotFoundError('Missing files: '+', '.join(missing))
    return pd.concat(rows,ignore_index=True)

def standardize(s):
    try:
        m=UNCHARGER.uncharge(CHOOSER.choose(Chem.MolFromSmiles(s)));Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m),Chem.MolToInchiKey(m)
    except Exception:return None,None

def fp(m,n):
    if n=='ECFP4':return GEN.GetFingerprint(m)
    if n=='RDKit':return Chem.RDKFingerprint(m,fpSize=2048)
    if n=='MACCS':return MACCSkeys.GenMACCSKeys(m)
    b=DataStructs.ExplicitBitVect(16384)
    for i,c in GEN.GetCountFingerprint(m).GetNonzeroElements().items():
        for j in range(min(c,8)):b.SetBit(i*8+j)
    return b

def score(ref,q,name,rng,k=10):
    rm=[Chem.MolFromSmiles(s) for s in ref.smiles];qm=[Chem.MolFromSmiles(s) for s in q.smiles]
    rf=[fp(m,name) for m in rm];qf=[fp(m,name) for m in qm];rk=ref.key.to_numpy()
    sc=lambda m:Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    sd={}
    for m,key in zip(rm,rk):sd.setdefault(sc(m),set()).add(key)
    idx=rng.choice(len(ref),min(800,len(ref)),replace=False)
    def raw(f,m,key):
        a=np.asarray(DataStructs.BulkTanimotoSimilarity(f,rf))[rk!=key];kk=min(k,len(a));s=sc(m)
        return [1-a.max(),np.partition(a,-kk)[-kk:].mean(),float(bool(s) and not(sd.get(s,set())-{key}))]
    cal=np.array([raw(rf[i],rm[i],rk[i]) for i in idx]);x=np.array([raw(f,m,key) for f,m,key in zip(qf,qm,q.key)])
    mean_knn=1-x[:,1].copy()
    baseline=max(np.median(cal[:,1]),1e-6)
    for a in (cal,x):a[:,1]=np.clip(1-a[:,1]/baseline,0,1)
    def cdf(a):
        return np.column_stack([(0.5+0.5*(np.searchsorted(np.sort(cal[:,j]),a[:,j],'left')+np.searchsorted(np.sort(cal[:,j]),a[:,j],'right')))/(len(cal)+1) for j in range(3)])
    z=cdf(x);corr=pd.DataFrame(cdf(cal)).corr(method='spearman').fillna(0).to_numpy(copy=True);np.fill_diagonal(corr,1);w=1/np.abs(corr).sum(axis=1);w/=w.sum()
    d = pd.DataFrame(x, columns=['D_NN', 'D_local', 'D_scaf'])
    d['DCNS'] = x.mean(axis=1)
    d['Equal'] = z.mean(axis=1)
    d['Redundancy-aware'] = z @ w
    d['Geometric'] = np.exp(np.log(np.maximum(z, 1e-8)).mean(axis=1))
    d['without_NN'] = x[:, [1, 2]].mean(axis=1)
    d['without_local'] = x[:, [0, 2]].mean(axis=1)
    d['without_scaf'] = x[:, [0, 1]].mean(axis=1)
    d['Redundancy_raw'] = x @ w
    d['Geometric_raw'] = np.prod(x, axis=1)**(1/3)
    d['Mean_kNN'] = mean_knn
    d['S_NN']=1-d.D_NN;d['Slocal']=1-mean_knn
    return d,baseline,w

def perturb(ref,rng,n):
    # Matched single-parent series: replace aromatic H with F, then Cl, then Br.
    # These are categorical edits, not an assumed monotonic novelty scale.
    rows=[]
    if n<=0:return pd.DataFrame()
    refkeys=set(ref.key)
    for _,r in ref.iloc[rng.permutation(len(ref))].iterrows():
        m=Chem.MolFromSmiles(r.smiles);sites=[a.GetIdx() for a in m.GetAtoms() if a.GetIsAromatic() and a.GetAtomicNum()==6 and a.GetTotalNumHs()>0]
        if not sites:continue
        site=sites[0];series=[]
        for atom in [9,17,35]:
            try:
                e=Chem.RWMol(m);i=e.AddAtom(Chem.Atom(atom));e.AddBond(site,i,Chem.BondType.SINGLE);v=e.GetMol();Chem.SanitizeMol(v);s,key=standardize(Chem.MolToSmiles(v))
                if key:series.append({'smiles':s,'key':key,'parent':r.key,'edit':Chem.GetPeriodicTable().GetElementSymbol(atom),'parent_smiles':r.smiles})
            except Exception:continue
        if len(series)==3 and not any(v['key'] in refkeys for v in series):rows.extend(series)
        if len(rows)>=3*n:break
    return pd.DataFrame(rows)


def curate(a,o):
    a.download=not a.reuse_downloads
    a.data_dir=o/'00 - raw downloads' if a.raw_dir is None else a.raw_dir
    if a.raw_dir is not None:a.download=False
    a.max_ic50=None;a.binding_only=False;a.resolve_years=False;a.last_complete_year=2026
    targets = json.loads(a.targets_json.read_text()) if a.targets_json else TARGETS
    if a.chembl_db is not None:
        folder = export_chembl_sqlite(a.chembl_db, o, targets)
    else:
        folder = download(o, targets) if a.download else a.data_dir
    df=load_csvs(folder,o,a)
    df=df.dropna(subset=['smiles']).copy();df[['smiles','key']]=pd.DataFrame([standardize(s) for s in df.smiles],index=df.index);df=df.dropna(subset=['key']);df['scaffold']=df.smiles.map(lambda s:Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(s))))
    df['year']=pd.to_numeric(df.year,errors='coerce');df.loc[~df.year.between(1900,a.last_complete_year),'year']=np.nan
    df=df.sort_values('year',na_position='last').drop_duplicates(['target','endpoint','key'])
    df.to_csv(result_file(o, '01 - dataset', 'curated_endpoint_candidates.csv'),index=False)
    if not a.hiv.exists():raise FileNotFoundError(f'HIV curated dataset required: {a.hiv}')
    h=pd.read_csv(a.hiv);hk=set(h.loc[h['set'].str.lower().isin(['literature','approved','chembl']),'inchikey'].dropna());df['overlap_hiv']=df.key.isin(hk)
    audit=[];selected=[]
    for target in TARGETS:
        g=df[df.target.eq(target)]; counts={}; before={}; dated={}
        for endpoint in ('IC50','Ki'):
            z=g[g.endpoint.eq(endpoint)];before[endpoint]=len(z);z=z[~z.overlap_hiv];counts[endpoint]=len(z);dated[endpoint]=int(z.year.notna().sum())
        # Prespecified selection: maximum unique non-HIV molecules; IC50 wins ties.
        winner=max(('IC50','Ki'),key=lambda e:counts[e]); chosen=g[g.endpoint.eq(winner)]
        audit.append([target,before['IC50'],before['Ki'],counts['IC50'],counts['Ki'],dated['IC50'],dated['Ki'],winner,counts[winner]])
        selected.append(chosen)
    pd.DataFrame(audit,columns=['target','unique_IC50_before_HIV_exclusion','unique_Ki_before_HIV_exclusion','unique_IC50','unique_Ki','dated_IC50','dated_Ki','selected_endpoint','final_dataset_size']).to_csv(result_file(o, '01 - dataset', 'endpoint_selection.csv'),index=False)
    df=pd.concat(selected,ignore_index=True);df.to_csv(result_file(o, '01 - dataset', 'curated_external_all.csv'),index=False)
    df.groupby('target').agg(n_molecules=('key','size'),n_scaffolds=('scaffold',lambda x:x[x.ne('')].nunique()),n_dated=('year','count'),first_year=('year','min'),last_year=('year','max'),hiv_overlap=('overlap_hiv','sum')).reindex(TARGETS).to_csv(result_file(o, '01 - dataset', 'dataset_selection_summary.csv'))
    df=df[~df.overlap_hiv].copy();df.to_csv(result_file(o, '01 - dataset', 'curated_external.csv'),index=False)
    assert df.groupby('target').endpoint.nunique().le(1).all(), 'Mixed endpoints'

    return df

FORMS=['D_NN','D_local','D_scaf','DCNS','Equal','Redundancy-aware','Geometric','without_NN','without_local','without_scaf','Redundancy_raw','Geometric_raw','Mean_kNN']
LABELS=['HCV NS3/4A','Influenza A NA','SARS-CoV-2 Mpro','HMGCR','DPP4','ACE','MAPK14','JAK1','InhA','hCA II','Mtb CA2']

def agreement(x,y):
    x=np.asarray(x);y=np.asarray(y);valid=np.isfinite(x)&np.isfinite(y);x=x[valid];y=y[valid]
    if not len(x):return [np.nan,np.nan,np.nan]
    k=max(1,int(np.ceil(.1*len(x))))
    aa=x>=np.sort(x)[-k];bb=y>=np.sort(y)[-k]
    rho=spearmanr(x,y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
    tau=kendalltau(x,y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
    return [rho,tau,(aa&bb).sum()/(aa|bb).sum()]

def structural(df,o,a):
    rows=[];cross=[];sens=[];scores=[];edits=[];audit=[];params=[];members=[];all_sens=[]
    for t in TARGETS:
        g=df[df.target.eq(t)].sort_values('key').reset_index(drop=True);n=len(g)
        if n<25:
            audit.append([t,n,0,0,'insufficient: need >=25']);continue
        nq=min(a.max_query,max(10,int(np.ceil(.2*n))));nr=n-nq
        audit.append([t,n,nr,nq,'eligible'])
        for rep in range(a.repeats):
            rng=np.random.default_rng(repeated_seeds(a.repeats, a.seed)[rep]);ix=rng.permutation(n);q=g.iloc[ix[:nq]].reset_index(drop=True);r=g.iloc[ix[nq:]].reset_index(drop=True)
            members.extend((t,rep,key,role) for role,part in [('reference',r),('query',q)] for key in part.key)
            byfp={};pp=perturb(r,np.random.default_rng(repeated_seeds(a.repeats, a.seed)[rep]),a.perturb_n)
            for f in a.fingerprints:
                print('Structural',t,rep+1,f,flush=True)
                d,b,w=score(r,q,f,np.random.default_rng(repeated_seeds(a.repeats, a.seed)[rep]));byfp[f]=d.DCNS.to_numpy();params.append([t,rep,f,b,*w]);scores.append(d.assign(target=t,repeat=rep,fingerprint=f,key=q.key.to_numpy()))
                for form in FORMS:
                    if form=='DCNS':continue
                    rows.append([t,rep,f,form,*agreement(d.DCNS,d[form])])
                for k in [5,10,20,30]:
                    if k>=len(r):continue
                    z=d if k==10 else score(r,q,f,np.random.default_rng(repeated_seeds(a.repeats, a.seed)[rep]),k=k)[0]
                    sens.append([t,rep,f,'k',k,len(r),*agreement(d.DCNS,z.DCNS)])
                    for form in FORMS:
                        if k != 10:all_sens.append([t,rep,f,form,'k',k,len(r),*agreement(d[form],z[form])])
                # Nested reference subsets; same query cohort and independently calibrated baseline.
                for frac in [.2,.4,.6,.8,1.]:
                    size=int(np.floor(frac*len(r)))
                    if size<11:continue
                    z=d if frac==1 else score(r.iloc[:size],q,f,np.random.default_rng(repeated_seeds(a.repeats, a.seed)[rep]))[0]
                    sens.append([t,rep,f,'reference_fraction',frac,size,*agreement(d.DCNS,z.DCNS)])
                    for form in FORMS:
                        if frac != 1:all_sens.append([t,rep,f,form,'reference_fraction',frac,size,*agreement(d[form],z[form])])
                if len(pp):
                    z,_,_=score(r,pp,f,np.random.default_rng(repeated_seeds(a.repeats, a.seed)[rep]));edits.append(pd.concat([pp.reset_index(drop=True),z],axis=1).assign(target=t,repeat=rep,fingerprint=f))
            if 'ECFP4' in byfp:
                for f,v in byfp.items():
                    if f=='ECFP4':continue
                    cross.append([t,rep,f,*agreement(byfp['ECFP4'],v)])
    metrics=['spearman','kendall','jaccard_top10_including_ties']
    def save(rows,cols,name):
        d=pd.DataFrame(rows,columns=cols);d.to_csv(result_file(o, '02 - structural validation', name+'.csv'),index=False);return d
    rr=save(rows,['target','repeat','fingerprint','formula']+metrics,'structural_formulation_agreement')
    cc=save(cross,['target','repeat','fingerprint']+metrics,'structural_cross_fingerprint')
    ss=save(sens,['target','repeat','fingerprint','analysis','value','n_reference']+metrics,'structural_sensitivity')
    save(all_sens,['target','repeat','fingerprint','formula','analysis','value','n_reference']+metrics,'sensitivity_all_formulations')
    save(audit,['target','n_molecules','n_reference','n_query','status'],'structural_eligibility')
    save(params,['target','repeat','fingerprint','baseline','w_NN','w_local','w_scaf'],'structural_calibration')
    save(members,['target','repeat','key','role'],'structural_split_membership')
    if scores:pd.concat(scores).to_csv(result_file(o, '02 - structural validation', 'structural_scores.csv'),index=False)
    ee=pd.concat(edits,ignore_index=True) if edits else pd.DataFrame()
    if not ee.empty:ee.to_csv(result_file(o, '02 - structural validation', 'structural_perturbations.csv'),index=False)
    return rr,cc,ss,ee

METRIC_LABELS={'spearman':'Spearman rho','kendall':'Kendall tau','jaccard_top10_including_ties':'Top-decile Jaccard (ties included)'}
FORM_LABELS={'DCNS':'DCNS (Eq. 4)','D_NN':'D_NN','D_local':'D_local','D_scaf':'D_scaf','Redundancy_raw':'Redundancy-aware (raw)','Geometric_raw':'Geometric (raw)','Mean_kNN':'Mean kNN dissimilarity','Equal':'Equal (cal.)','Redundancy-aware':'Redundancy-aware (cal.)','Geometric':'Geometric (cal.)','without_NN':'Without NN','without_local':'Without local','without_scaf':'Without scaffold'}
def draw_boxes(ax,d,group,metric,forms):
    colors=['#555555' if v=='DCNS' else '#4477AA' if v.startswith('D_') else '#CC8844' if v.startswith('without') else '#228833' for v in forms]
    for i,(v,c) in enumerate(zip(forms,colors),1):
        x=d.loc[d[group].eq(v),metric].dropna().to_numpy(float)
        if not len(x):
            ax.text(i,.04,'NA',transform=ax.get_xaxis_transform(),ha='center',fontsize=8);continue
        ax.boxplot(x,positions=[i],widths=.52,patch_artist=True,boxprops={'facecolor':c,'alpha':.25},medianprops={'color':c,'linewidth':2},showfliers=False)
        if len(x)<=30:ax.scatter(i+np.linspace(-.11,.11,len(x)),x,s=12,color=c,alpha=.65,zorder=3)
    ax.set_xticks(range(1,len(forms)+1),[FORM_LABELS.get(v,v) for v in forms],rotation=35,ha='right')

def score_figures(path,o,a):
    if not path.exists():return
    d=pd.read_csv(path)
    for (t,f),g in d.groupby(['target','fingerprint']):
        if f not in a.fingerprints:continue
        # One observation per molecule: median across its available query splits.
        g=g.groupby('key')[FORMS].median().reset_index()
        fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
        for ax,forms,title in zip(axes,[['DCNS','D_NN','D_local','D_scaf','without_NN','without_local','without_scaf','Redundancy_raw','Geometric_raw','Mean_kNN'],['Equal','Redundancy-aware','Geometric']],['Components without percentile transformation','Percentile-calibrated formulations']):
            vals=g.melt(id_vars='key',value_vars=forms,var_name='formula',value_name='score');draw_boxes(ax,vals,'formula','score',forms);ax.set_title(title);ax.set_ylim(-.03,1.03)
        axes[0].set_ylabel('Molecular novelty score');fig.suptitle(f'{LABELS[list(TARGETS).index(t)]} | {f} | {len(g)} unique query molecules');fig.tight_layout();fig.savefig(o/f'target_{t}_{f}_score_distributions.png',dpi=400,bbox_inches='tight');fig.savefig(o/f'target_{t}_{f}_score_distributions.pdf',bbox_inches='tight');plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharex=True,sharey=True)
        for ax,v in zip(axes,['Equal','Redundancy-aware','Geometric']):
            ax.scatter(g.DCNS,g[v],s=9,alpha=.45);ax.set_title(FORM_LABELS[v]);ax.set_xlabel('DCNS (Eq. 4)');ax.set_xlim(0,1);ax.set_ylim(0,1)
        axes[0].set_ylabel('Alternative DCNS (calibrated)');fig.suptitle(f'{LABELS[list(TARGETS).index(t)]} | {f} | molecule-level median scores');fig.tight_layout();fig.savefig(o/f'target_{t}_{f}_score_scatter.png',dpi=400,bbox_inches='tight');fig.savefig(o/f'target_{t}_{f}_score_scatter.pdf',bbox_inches='tight');plt.close(fig)

def sensitivity_figures(ss, o, a, analyses=('k', 'reference_fraction'), metrics=('spearman', 'jaccard_top10_including_ties')):
    """Plot saved sensitivity results; no molecular scoring or network access."""
    o.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    for f in a.fingerprints:
        for analysis in analyses:
            for metric in metrics:
                subset = ss[(ss.fingerprint == f) & (ss.analysis == analysis) & ss.target.isin(TARGETS)]
                if subset.empty:
                    continue
                fig, axes = plt.subplots(4, 3, figsize=(12, 9), sharey=True)
                for t, ax in zip(TARGETS, axes.flat):
                    z = subset[subset.target == t]
                    v = z.groupby('value')[metric].agg(['median', 'min', 'max'])
                    ax.plot(v.index, v['median'], 'o-')
                    ax.fill_between(v.index.to_numpy(float), v['min'].to_numpy(float), v['max'].to_numpy(float), alpha=.2)
                    ax.set_title(LABELS[list(TARGETS).index(t)])
                    ax.axhline(1, ls='--', color='0.4', lw=.8)
                    if analysis == 'k':
                        ax.set_xticks([5, 10, 20, 30])
                    else:
                        ax.set_xticks([.2, .4, .6, .8, 1.])
                        ax.set_xlim(.16, 1.04)
                # Shared scale across all targets; retain every finite observation.
                ymin, ymax = (-1 if metric == 'spearman' else 0), 1.005
                if metric == 'spearman':
                    values = subset[metric].to_numpy(float)
                    values = values[np.isfinite(values)]
                    if values.size:
                        step = .01 if analysis == 'k' else .05
                        ymin = max(-1., min(.99, np.floor((values.min() - .005) / step) * step))
                axes.flat[0].set_ylim(ymin, ymax)
                axes.flat[-1].set_visible(False)
                fig.supxlabel('Neighborhood size k' if analysis == 'k' else 'Reference fraction')
                fig.supylabel(METRIC_LABELS[metric]+' vs baseline (k=10, full reference)')
                fig.suptitle(f'{f}: median and range across repeated splits')
                name = f'fig_sensitivity_{analysis}_{metric}_{f}'
                fig.tight_layout()
                fig.savefig(o/(name+'.png'), dpi=400, bbox_inches='tight')
                fig.savefig(o/(name+'.pdf'), bbox_inches='tight')
                plt.close(fig)


def structural_figures(rr,cc,ss,ee,o,a):
    o.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout();fig.savefig(o/(name+'.png'),dpi=400,bbox_inches='tight');fig.savefig(o/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    def heat(d,col,metric,columns,name,title):
        if d.empty:return
        z=d.pivot_table(index='target',columns=col,values=metric,aggfunc='median').reindex(index=list(TARGETS),columns=columns)
        z.to_csv(o/(name+'.csv'));fig,ax=plt.subplots(figsize=(max(7,len(columns)*1.1+2),5));im=ax.imshow(np.ma.masked_invalid(z.to_numpy(float)),aspect='auto',cmap='viridis_missing',vmin=0 if 'jaccard' in metric else -1,vmax=1)
        ax.set_xticks(range(len(columns)),[FORM_LABELS.get(v,v) for v in columns],rotation=40,ha='right');ax.set_yticks(range(len(TARGETS)),LABELS);ax.set_title(title)
        for i in range(len(z)):
            for j in range(len(columns)):
                v=z.iloc[i,j];ax.text(j,i,'NA' if pd.isna(v) else f'{v:.2f}',ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=1))
        fig.colorbar(im,ax=ax,label=METRIC_LABELS[metric]);save(fig,name)
    for f in a.fingerprints:
        for metric in ['spearman','kendall','jaccard_top10_including_ties']:
            heat(rr[rr.fingerprint.eq(f)],'formula',metric,[x for x in FORMS if x!='DCNS'],f'fig_structural_{metric}_{f}',f'Agreement with DCNS (Eq. 4) | {f} | median across splits')
    for metric in ['spearman','kendall','jaccard_top10_including_ties']:
        heat(cc,'fingerprint',metric,[f for f in a.fingerprints if f!='ECFP4'],f'fig_cross_fingerprint_{metric}',f'DCNS (Eq. 4): agreement with ECFP4 | median across splits')
    sensitivity_figures(ss, o, a)
    for f in a.fingerprints:
        if not ee.empty:
            fig,axes=plt.subplots(4,3,figsize=(12,9),sharey=True)
            for t,ax in zip(TARGETS,axes.flat):
                z=ee[(ee.target==t)&(ee.fingerprint==f)];ax.boxplot([z.loc[z.edit.eq(e),'DCNS'].to_numpy() for e in ['F','Cl','Br']],tick_labels=['F','Cl','Br']);ax.set_title(t);ax.set_ylim(0,1)
            axes.flat[-1].set_visible(False);fig.supylabel('DCNS (Eq. 4) (score)');fig.suptitle(f'Categorical halogen edits | {f} | parent retained in reference');save(fig,f'fig_structural_perturbation_{f}')
    for t in TARGETS:
        for f in a.fingerprints:
            z=rr[(rr.target==t)&(rr.fingerprint==f)]
            if z.empty:continue
            for metric in METRIC_LABELS:
                fig,ax=plt.subplots(figsize=(11,5));forms=[v for v in FORMS if v!='DCNS']
                draw_boxes(ax,z,'formula',metric,forms)
                ax.axhline(1,ls='--',color='0.35',label='Perfect agreement with DCNS (Eq. 4)')
                ax.set_ylabel(METRIC_LABELS[metric]+' vs DCNS (Eq. 4)');ax.set_xlabel('Novelty score formulation');ax.set_ylim(-1 if metric!='jaccard_top10_including_ties' else 0,1.06)
                ax.set_title(LABELS[list(TARGETS).index(t)]+f' | {f} | repeated reference–query splits');ax.legend(loc='lower left',fontsize=8)
                name='target_'+t+'_structural' if f=='ECFP4' and metric=='kendall' else f'target_{t}_{f}_{metric}'
                save(fig,name)
    score_figures(result_file(a.out, '02 - structural validation', 'structural_scores.csv'),o,a)


from itertools import combinations
from sklearn.metrics import average_precision_score

def unbiased(o,a):
    out=o/'05 - figures pairwise';out.mkdir(exist_ok=True)
    forms=FORMS
    if not a.figures_only:
        d=pd.read_csv(result_file(o, '02 - structural validation', 'structural_scores.csv')); forms=[f for f in FORMS if f in d]
        rows=[]; cross=[]
        for (t,rep,f),g in d.groupby(['target','repeat','fingerprint']):
            for x,y in combinations(forms,2):rows.append([t,rep,f,x,y,*agreement(g[x],g[y])])
        for (t,rep),g in d.groupby(['target','repeat']):
            for form in forms:
                pv=g.pivot(index='key',columns='fingerprint',values=form)
                for x,y in combinations(pv.columns,2):cross.append([t,rep,form,x,y,*agreement(pv[x],pv[y])])
    metrics=list(METRIC_LABELS)
    for data,kind,group,labels in [(None if a.figures_only else rows,'formulations','fingerprint',forms),(None if a.figures_only else cross,'fingerprints','formula',a.fingerprints)]:
        if a.figures_only:
            z=pd.read_csv(result_file(o, '03 - pairwise validation', f'pairwise_{kind}.csv'))
        else:
            z=pd.DataFrame(data,columns=['target','repeat',group,'method_a','method_b',*metrics]);z.to_csv(result_file(o, '03 - pairwise validation', f'pairwise_{kind}.csv'),index=False)
        for (t,g),h in z.groupby(['target',group]):
            for metric in metrics:
                m=pd.DataFrame(np.nan,index=labels,columns=labels)
                for (x,y),v in h.groupby(['method_a','method_b'])[metric].median().items():m.loc[x,y]=m.loc[y,x]=v
                fig,ax=plt.subplots(figsize=(max(5,len(labels)*.65),max(4,len(labels)*.6)));im=ax.imshow(m,cmap='viridis_missing',vmin=0 if 'jaccard' in metric else -1,vmax=1)
                ax.set_xticks(range(len(labels)),labels,rotation=55,ha='right');ax.set_yticks(range(len(labels)),labels)
                for i in range(len(labels)):
                    for j in range(len(labels)):
                        v=m.iloc[i,j];ax.text(j,i,'—' if not np.isfinite(v) else f'{v:.2f}',ha='center',va='center',fontsize=7,color='black',bbox=dict(facecolor='white',alpha=.65,edgecolor='none',pad=.5))
                ax.set_title(f'{t} | {g} | {metric}');fig.colorbar(im,ax=ax);fig.tight_layout()
                for ext in ['png','pdf']:fig.savefig(out/f'{kind}_{t}_{g}_{metric}.{ext}',dpi=400)
                plt.close(fig)
    # Controlled parent-retained vs parent-removed reference experiment. Same queries,
    # matched reference size, same formulas and fingerprints. Not ground truth novelty.
    if a.figures_only:
        b=pd.read_csv(result_file(o, '03 - pairwise validation', 'controlled_parent_benchmark.csv'))
    else:
        source=result_file(o, '01 - dataset', 'curated_external.csv'); membership=result_file(o, '02 - structural validation', 'structural_split_membership.csv')
        if not source.exists() or not membership.exists():return
        df=pd.read_csv(source);mem=pd.read_csv(membership);bench=[]; detail=[]
        for (t,rep),g in mem.groupby(['target','repeat']):
            r=df[(df.target==t)&df.key.isin(g.loc[g.role=='reference','key'])].sort_values('key').reset_index(drop=True)
            pp=perturb(r,np.random.default_rng(repeated_seeds(a.repeats, a.seed)[rep]),min(a.perturb_n,30,len(r)//4))
            if pp.empty:continue
            parents=set(pp.parent);other=r[~r.key.isin(parents)];n=len(parents)
            if len(other)-n<11:continue
            drop=set(other.sample(n=n,random_state=repeated_seeds(a.repeats, a.seed)[rep]).key)
            refs=[r[~r.key.isin(drop)],other]
            for f in a.fingerprints:
                v=[score(ref,pp,f,np.random.default_rng(repeated_seeds(a.repeats, a.seed)[rep]))[0] for ref in refs]
                for form in forms:
                    x,y=v[0][form].to_numpy(),v[1][form].to_numpy();delta=y-x
                    # Parent-level aggregation prevents treating three edits as independent.
                    tmp=pd.DataFrame({'parent':pp.parent,'retained':x,'removed':y}).groupby('parent').median()
                    bench.append([t,rep,f,form,len(tmp),np.median(tmp.removed-tmp.retained),np.mean(tmp.removed>tmp.retained)+.5*np.mean(tmp.removed==tmp.retained),roc_auc_score(np.repeat([0,1],len(tmp)),np.r_[tmp.retained,tmp.removed]),average_precision_score(np.repeat([0,1],len(tmp)),np.r_[tmp.retained,tmp.removed])])
                    detail.extend([t,rep,f,form,key,parent,edit,xx,yy] for key,parent,edit,xx,yy in zip(pp.key,pp.parent,pp.edit,x,y))
        b=pd.DataFrame(bench,columns=['target','repeat','fingerprint','formula','n_parents','median_paired_delta','paired_direction_accuracy','auc','auprc']);b.to_csv(result_file(o, '03 - pairwise validation', 'controlled_parent_benchmark.csv'),index=False)
        pd.DataFrame(detail,columns=['target','repeat','fingerprint','formula','key','parent','edit','parent_retained','parent_removed']).to_csv(result_file(o, '03 - pairwise validation', 'controlled_parent_scores.csv'),index=False)
    if not b.empty:
        for f,g in b.groupby('fingerprint'):
            for metric in ['paired_direction_accuracy','auc','auprc','median_paired_delta']:
                m=g.pivot_table(index='target',columns='formula',values=metric,aggfunc='median').reindex(index=list(TARGETS),columns=forms);fig,ax=plt.subplots(figsize=(12,6));im=ax.imshow(m,cmap='viridis_missing',aspect='auto',vmin=-1 if metric=='median_paired_delta' else 0,vmax=1);ax.set_xticks(range(len(forms)),forms,rotation=55,ha='right');ax.set_yticks(range(len(m)),m.index);
                for i in range(len(m)):
                    for j in range(len(forms)):
                        v=m.iloc[i,j];ax.text(j,i,'NA' if pd.isna(v) else f'{v:.2f}',ha='center',va='center',fontsize=7)
                fig.colorbar(im,ax=ax);ax.set_title(f'Controlled parent removal | {f} | {metric}');fig.tight_layout();fig.savefig(out/f'benchmark_{f}_{metric}.png',dpi=400);fig.savefig(out/f'benchmark_{f}_{metric}.pdf');plt.close(fig)


def complementarity(o,a):
    """Within-split comparisons only; no pooling of incompatible reference baselines.
    All eligible pairs contribute to summaries; examples are descriptive, not independent tests.
    """
    from rdkit.Chem import Draw
    out=o/'05 - figures complementarity';out.mkdir(exist_ok=True)
    if a.figures_only:
        z=pd.read_csv(result_file(o, '04 - complementarity', 'matched_NN_pair_summary.csv'))
        ex=pd.read_csv(result_file(o, '04 - complementarity', 'matched_NN_examples.csv'))
        r=pd.read_csv(result_file(o, '04 - complementarity', 'molecular_rank_shifts.csv'))
    else:
        d=pd.read_csv(result_file(o, '02 - structural validation', 'structural_scores.csv'))
        meta=pd.read_csv(result_file(o, '01 - dataset', 'curated_external.csv'))[['target','key','smiles','scaffold']].fillna('')
        d=d.merge(meta,on=['target','key'],validate='many_to_one')
        out=o/'05 - figures complementarity';out.mkdir(exist_ok=True)
        summaries=[];examples=[];ranks=[];correlations=[]
        for (t,rep,f),g in d.groupby(['target','repeat','fingerprint']):
            g=g.sort_values('key').reset_index(drop=True)
            nn=g.D_NN.to_numpy();loc=g.D_local.to_numpy();sc=g.D_scaf.to_numpy();v=g.DCNS.to_numpy()
            rn=rankdata(nn)/len(g);rv=rankdata(v)/len(g)
            for j,row in g.iterrows():
                ranks.append([t,rep,f,row.key,row.smiles,nn[j],loc[j],sc[j],v[j],rn[j],rv[j],rv[j]-rn[j]])
            for x,y in combinations(['D_NN','D_local','D_scaf','DCNS','Mean_kNN'],2):
                correlations.append([t,rep,f,x,y,*agreement(g[x],g[y])])
            i,j=np.triu_indices(len(g),1)
            dn=nn[j]-nn[i];dl=loc[j]-loc[i];ds=sc[j]-sc[i];dv=v[j]-v[i]
            for tol in [.005,.01,.02]:
                close=np.abs(dn)<=tol
                for kind,mask in [('all_near_NN',close),('local_context',close&(ds==0)),('scaffold_context',close&(np.abs(dl)<=.02)&(ds!=0))]:
                    ix=np.flatnonzero(mask);z=np.abs(dv[ix]);n=len(ix)
                    summaries.append([t,rep,f,tol,kind,n,int((z>=.05).sum()),int((z>=.10).sum()),float(np.median(z)) if n else np.nan,float(np.quantile(z,.9)) if n else np.nan,float(z.max()) if n else np.nan,int(((dn[ix]*dv[ix])<0).sum())])
                    if tol!=.01 or not n:continue
                    # Representative median-gap and largest-gap examples; both disclosed.
                    order=ix[np.argsort(z,kind='stable')]
                    for selection,h in [('median_gap',order[(n-1)//2]),('maximum_gap',order[-1])]:
                        x,y=i[h],j[h]
                        if v[x]>v[y]:x,y=y,x
                        row=dict(target=t,repeat=rep,fingerprint=f,kind=kind,selection=selection,n_eligible_pairs=n)
                        for label,k in [('A',x),('B',y)]:
                            for col in ['key','smiles','scaffold','D_NN','D_local','D_scaf','DCNS','Mean_kNN']:
                                row[label+'_'+col]=g.loc[k,col]
                        row.update(delta_NN=nn[y]-nn[x],delta_local=loc[y]-loc[x],delta_scaf=sc[y]-sc[x],delta_DCNS=v[y]-v[x])
                        examples.append(row)
        cols=['target','repeat','fingerprint','NN_tolerance','comparison','n_pairs','n_gap_ge_005','n_gap_ge_010','median_abs_gap','q90_abs_gap','max_abs_gap','n_rank_reversals']
        z=pd.DataFrame(summaries,columns=cols);z.to_csv(result_file(o, '04 - complementarity', 'matched_NN_pair_summary.csv'),index=False)
        ex=pd.DataFrame(examples);ex.to_csv(result_file(o, '04 - complementarity', 'matched_NN_examples.csv'),index=False)
        r=pd.DataFrame(ranks,columns=['target','repeat','fingerprint','key','smiles','D_NN','D_local','D_scaf','DCNS','NN_percentile','DCNS_percentile','rank_shift']);r.to_csv(result_file(o, '04 - complementarity', 'molecular_rank_shifts.csv'),index=False)
        pd.DataFrame(correlations,columns=['target','repeat','fingerprint','method_a','method_b',*METRIC_LABELS]).to_csv(result_file(o, '04 - complementarity', 'component_complementarity.csv'),index=False)
        r['abs_shift']=r.rank_shift.abs();r.groupby(['target','repeat','fingerprint']).abs_shift.agg(['median','mean','max']).to_csv(result_file(o, '04 - complementarity', 'rank_shift_summary.csv'))
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=600,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    for f in a.fingerprints:
        h=z[(z.fingerprint==f)&(z.NN_tolerance==.01)].copy();h['fraction_gap_ge_005']=h.n_gap_ge_005/h.n_pairs.replace(0,np.nan)
        fig,ax=plt.subplots(figsize=(9,5));m=h.pivot_table(index='target',columns='comparison',values='fraction_gap_ge_005',aggfunc='median').reindex(TARGETS);m.plot.bar(ax=ax);ax.set_ylabel('Fraction of matched pairs with |ΔDCNS| ≥ 0.05');ax.set_xlabel('');ax.legend(fontsize=8);save(fig,'matched_NN_gap_'+f)
        fig,axes=plt.subplots(4,3,figsize=(12,10),sharex=True,sharey=True)
        for t,ax in zip(TARGETS,axes.flat):
            q=r[(r.target==t)&(r.fingerprint==f)];ax.scatter(q.D_NN,q.DCNS,c=q.D_scaf,cmap='coolwarm',vmin=0,vmax=1,s=5,alpha=.35);ax.set_title(t);ax.set_xlim(0,1);ax.set_ylim(0,1)
        axes.flat[-1].set_visible(False);fig.legend(handles=[plt.Line2D([],[],marker='o',linestyle='None',color=plt.get_cmap('coolwarm')(0.),label='D_scaf = 0 (shared or empty)'),plt.Line2D([],[],marker='o',linestyle='None',color=plt.get_cmap('coolwarm')(1.),label='D_scaf = 1 (absent)')],loc='lower right',bbox_to_anchor=(.97,.10),frameon=False);fig.supxlabel('Nearest-neighbor dissimilarity');fig.supylabel('DCNS (Eq. 4)');save(fig,'DCNS_vs_NN_'+f)
    if not ex.empty:
        # Fixed first repeat and ECFP4; no selection of best-performing split.
        for (t,kind),g in ex[(ex.fingerprint=='ECFP4')&(ex.repeat==0)].groupby(['target','kind']):
            mols=[];legends=[]
            for _,row in g.iterrows():
                for lab in ['A','B']:
                    mols.append(Chem.MolFromSmiles(row[lab+'_smiles']));legends.append(f"{row.selection} {lab}\nDCNS={row[lab+'_DCNS']:.3f}; NN={row[lab+'_D_NN']:.3f}\nLocal={row[lab+'_D_local']:.3f}; scaffold={row[lab+'_D_scaf']:.0f}")
            if all(m is not None for m in mols):Draw.MolsToGridImage(mols,molsPerRow=2,subImgSize=(500,320),legends=legends).save(out/f'example_{t}_{kind}.png')


def main():
    import shutil
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=result_root("5.4", base));p.add_argument('--hiv',type=Path,default=None);p.add_argument('--curated',type=Path);p.add_argument('--raw-dir',type=Path);p.add_argument('--chembl-db',type=Path,help='Read a local ChEMBL SQLite database instead of the API');p.add_argument('--reuse-downloads',action='store_true');p.add_argument('--targets-json',type=Path);p.add_argument('--fingerprints',nargs='+',choices=FP_NAMES,default=FP_NAMES);p.add_argument('--seed',type=int,default=DEFAULT_SEED);p.add_argument('--repeats',type=int,default=5);p.add_argument('--max-query',type=int,default=500);p.add_argument('--perturb-n',type=int,default=100);p.add_argument('--figures-only',action='store_true');p.add_argument('--sensitivity-only',action='store_true',help='Regenerate neighborhood-size and reference-coverage Spearman plots from saved CSV; no scoring');a=p.parse_args()
    if a.chembl_db is not None:
        if not a.chembl_db.is_file():
            p.error(f'ChEMBL SQLite database missing: {a.chembl_db}')
        if a.raw_dir is not None or a.curated is not None or a.reuse_downloads:
            p.error('--chembl-db must be used without --raw-dir, --curated or --reuse-downloads')
    if a.hiv is None:
        a.hiv = result_root("1", base)/'01 - dataset' / 'ro5_physicochemical_descriptors.csv'
    if not (a.figures_only or a.sensitivity_only) and not a.hiv.is_file():
        p.error(f'Curated HIV dataset missing: {a.hiv}. Use --hiv with the curated Step 1 CSV.')
    if a.repeats<1 or a.max_query<10 or a.perturb_n<0:p.error('Invalid parameters')
    o=a.out.resolve();a.out=o;o.mkdir(parents=True,exist_ok=True)
    if a.sensitivity_only or a.figures_only:
        manifest = result_file(o, '06 - execution', 'structural_manifest.json')
        if not manifest.is_file() or json.loads(manifest.read_text()).get('formula') != '(D_NN + D_local + D_scaf) / 3':
            p.error('Run full Eq. (4) scoring in this output directory before regenerating figures.')
    if a.sensitivity_only:
        ss = pd.read_csv(result_file(o, '02 - structural validation', 'structural_sensitivity.csv'))
        sensitivity_figures(ss, o/'05 - figures structural', a, analyses=('k', 'reference_fraction'), metrics=('spearman',))
        print('Finished sensitivity plots:', o/'05 - figures structural', flush=True)
        return
    if a.figures_only:
        rr=pd.read_csv(result_file(o, '02 - structural validation', 'structural_formulation_agreement.csv'));cc=pd.read_csv(result_file(o, '02 - structural validation', 'structural_cross_fingerprint.csv'));ss=pd.read_csv(result_file(o, '02 - structural validation', 'structural_sensitivity.csv'));ep=result_file(o, '02 - structural validation', 'structural_perturbations.csv');ee=pd.read_csv(ep) if ep.exists() else pd.DataFrame()
    else:
        source=a.curated
        previous=result_root("5.4", base)/'01 - dataset'/'curated_external.csv'
        if source is None and a.chembl_db is None and not a.reuse_downloads and a.raw_dir is None and previous.exists():source=previous
        if source is not None:
            source=source.resolve();df=pd.read_csv(source)
            df['category'] = df['target'].map(GROUPS)
            for name in ['input_audit.csv','endpoint_selection.csv','dataset_selection_summary.csv','curated_endpoint_candidates.csv','curated_external_all.csv']:
                f=source.parent/name
                if f.exists() and f.resolve()!=result_file(o, '01 - dataset', name).resolve():shutil.copy2(f,result_file(o, '01 - dataset', name))
            df.to_csv(result_file(o, '01 - dataset', 'curated_external.csv'),index=False)
        else:df=curate(a,o)
        df['scaffold']=df.scaffold.fillna('')
        if df[['key','smiles']].isna().any().any() or df.duplicated(['target','key']).any():raise ValueError('Invalid or duplicate curated entries')
        if set(df.target)!=set(TARGETS) or not df.groupby('target').endpoint.nunique().eq(1).all() or not df.endpoint.isin(['IC50','Ki']).all():raise ValueError('Expected eleven target-specific single-endpoint datasets')
        if not a.hiv.exists():raise FileNotFoundError(a.hiv)
        h=pd.read_csv(a.hiv);hk=set(h.loc[h['set'].str.lower().isin(['literature','approved','chembl']),'inchikey'].dropna())
        if df.key.isin(hk).any():raise ValueError('HIV overlap in curated reference')
        df.groupby(['target','endpoint']).agg(n_molecules=('key','size'),n_scaffolds=('scaffold',lambda x:x[x.ne('')].nunique())).reset_index().to_csv(result_file(o, '01 - dataset', 'final_dataset_counts.csv'),index=False)
        rr,cc,ss,ee=structural(df,o,a)
    structural_figures(rr,cc,ss,ee,o/'05 - figures structural',a)
    unbiased(o,a)
    complementarity(o,a)
    if not a.figures_only:
        (result_file(o, '06 - execution', 'structural_manifest.json')).write_text(json.dumps(dict(arguments=vars(a),repeat_seeds=repeated_seeds(a.repeats, a.seed),date=datetime.date.today().isoformat(),formula='(D_NN + D_local + D_scaf) / 3',limitations=['Repeated splits and matched pairs are dependent; summaries are descriptive.','Parent removal is a controlled reference-context stress test, not ground-truth novelty.','Examples selected by median and maximum absolute gap, not predictive validation.','Influenza A pools strains; target and assay metadata require audit.','Reference coverage and fingerprint choice affect scores.'],matched_NN_tolerances=[.005,.01,.02],matched_local_tolerance=.02),default=str,indent=2))
    print('Finished:',o,flush=True)

if __name__=='__main__':main()
