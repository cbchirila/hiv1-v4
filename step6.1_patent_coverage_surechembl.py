#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 6 — Literature (AIM/CM) versus SureChEMBL only.

Inputs: saved Step 1 registry and SureChEMBL index/metadata files.
Output: results - step6.1/ (next to this script).

Run: python step6.1_patent_coverage_surechembl.py
P-DCNS is computed by step6.2_patent_novelty_pdcns.py.
"""
from step0d_result_layout import result_file, result_root
from step0c_pipeline_config import DEFAULT_SEED
import argparse, json, math, re, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ks_2samp, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdMolDescriptors, Descriptors, Crippen, Lipinski
from rdkit.Chem.Scaffolds import MurckoScaffold

SEED=DEFAULT_SEED
COLORS={'AIM':'#27649c','CM':'#e18b3b','Approved':'#55a868','ChEMBL':'#8172b3','DrugCentral':'#777777'}

def find_col(df, options, required=False):
    lookup={str(c).lower().replace(' ','').replace('_',''):c for c in df.columns}
    for option in options:
        key=option.lower().replace(' ','').replace('_','')
        if key in lookup: return lookup[key]
    if required: raise ValueError(f'Missing column {options}; available: {list(df.columns)}')
    return None

def read_smi_and_labels(smi_path, label_path, out):
    """Load whitespace-delimited SMILES + identifier; label table by ID or order.

    Positional labels are accepted only if every row is explicitly labeled and
    counts match; records are not silently assigned to AIM/CM.
    """
    lines=[x.strip() for x in Path(smi_path).read_text(encoding='utf-8-sig').splitlines() if x.strip() and not x.lstrip().startswith('#')]
    records=[]
    for n,line in enumerate(lines,1):
        parts=line.split()
        if parts[0].lower() in ('smiles','canonical_smiles'): continue
        records.append(dict(SMILES=parts[0],Compound_ID=parts[1] if len(parts)>1 else f'CPD_{n:03d}'))
    if not records: raise ValueError('123_cpds.smi has no molecules')
    # Support tabular files with headers, two-column ID/group, or one label per line.
    raw=[x.strip() for x in Path(label_path).read_text(encoding='utf-8-sig').splitlines() if x.strip() and not x.lstrip().startswith('#')]
    parsed=[]
    for line in raw:
        tokens=[x.strip() for x in re.split(r'[\t;,]+|\s{2,}',line) if x.strip()]
        if len(tokens)==1: tokens=line.split()
        if any(x.upper() in ('AIM','CM') for x in tokens):
            grp=next(x.upper() for x in tokens if x.upper() in ('AIM','CM'))
            other=[x for x in tokens if x.upper() not in ('AIM','CM')]
            parsed.append((other[0] if other else None,grp))
    if not parsed: raise ValueError('No AIM/CM labels detected in CM_AIM.txt')
    mapping={i:g for i,g in parsed if i is not None}
    ids=[r['Compound_ID'] for r in records]
    if mapping and all(i in mapping for i in ids):
        groups=[mapping[i] for i in ids]; mode='identifier'
    elif len(parsed)==len(records) and (all(i is None for i,g in parsed) or all(i in ids for i,g in parsed)):
        if any(i is not None for i,g in parsed) and not all(i==rec['Compound_ID'] for (i,g),rec in zip(parsed,records)):
            raise ValueError('CM_AIM.txt IDs are not aligned; refusing positional assignment')
        groups=[g for _,g in parsed]; mode='position'
    else:
        raise ValueError(f'Cannot safely align {len(parsed)} labels with {len(records)} molecules. Provide ID + AIM/CM or one label per molecule.')
    for r,g in zip(records,groups): r['Group']=g
    df=pd.DataFrame(records)
    df.to_csv(result_file(out, '01 - dataset', 'literature_labels_resolved.csv'),index=False)
    (result_file(out, '01 - dataset', 'literature_label_alignment.txt')).write_text(f'Alignment: {mode}\nAIM: {(df.Group=="AIM").sum()}\nCM: {(df.Group=="CM").sum()}\n')
    return df



def read_set(path, setname, curated=False):
    if str(path).lower().endswith('.smi'):
        records=[]
        with open(path,encoding='utf-8-sig') as handle:
            for line_no,line in enumerate(handle,1):
                line=line.strip()
                if not line or line.startswith('#'): continue
                parts=line.split()
                if parts[0].lower() in ('smiles','canonical_smiles'): continue
                # Standard SMILES file: SMILES [compound identifier].
                records.append({'SMILES':parts[0], 'Compound_ID':parts[1] if len(parts)>1 else f'{setname}_{line_no}'})
        df=pd.DataFrame(records,columns=['SMILES','Compound_ID'])
    else:
        df=pd.read_parquet(path) if str(path).lower().endswith('.parquet') else pd.read_csv(path,low_memory=False,dtype={"Compound_ID":str} if curated else None)
    sm=find_col(df,['SMILES','canonical_smiles','smiles_standardized','mol_smiles'],True)
    idc=find_col(df,['Compound_ID','compound_id','ID','Name','molecule_chembl_id'])
    group=find_col(df,['Group','Source_Group','Method','Approach'])
    virus=find_col(df,['Virus_Group','Virus','Viral_Group','Target_Virus'])
    year=find_col(df,['publication_year','Year','PubYear'])
    rows=[]; bad=0; duplicates=0; seen=set()
    for i,r in df.iterrows():
        raw=r[sm]
        if pd.isna(raw): bad+=1; continue
        try:
            mol=Chem.MolFromSmiles(str(raw))
            if mol is None: bad+=1; continue
            if not curated:
                mol=standardized_patent_mol(raw)
            if mol is None: bad+=1; continue
            Chem.RemoveStereochemistry(mol) if False else None
            canonical=Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
            key=safe_patent_key(mol)
            if not key: bad+=1; continue
            if curated and key != str(r["InChIKey"]): raise ValueError("Step 1 InChIKey mismatch")
            if key in seen: duplicates+=1; continue
            seen.add(key)
            scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            fp=AllChem.GetMorganGenerator(radius=2,fpSize=2048).GetFingerprint(mol)
            g=str(r[group]).strip().upper() if group and pd.notna(r[group]) else ''
            if g in ('AI','AI-BASED','AI BASED'): g='AIM'
            if g in ('CONVENTIONAL','CONVENTIONAL METHODS'): g='CM'
            v=str(r[virus]).strip() if virus and pd.notna(r[virus]) else ''
            y=pd.to_numeric(r[year],errors='coerce') if year else np.nan
            rows.append(dict(ID=str(r[idc]) if idc and pd.notna(r[idc]) else f'{setname}_{i+1}',
                             Set=setname,Group=g if setname=='Literature' else setname,
                             SMILES=canonical,InChIKey=key,Scaffold=scaffold,Virus_Group=v,
                             publication_year=y,MW=Descriptors.MolWt(mol),LogP=Crippen.MolLogP(mol),
                             TPSA=rdMolDescriptors.CalcTPSA(mol),Fsp3=rdMolDescriptors.CalcFractionCSP3(mol),
                             HBD=Lipinski.NumHDonors(mol),HBA=Lipinski.NumHAcceptors(mol),
                             RotB=Lipinski.NumRotatableBonds(mol),Rings=rdMolDescriptors.CalcNumRings(mol),fp=fp))
        except Exception:
            if curated: raise
            bad+=1
    if curated and len(rows)!=len(df): raise ValueError("Step 6 must preserve all Step 1 literature records")
    return rows,dict(input=len(df),valid=len(rows),invalid=bad,duplicate_within=duplicates)

def savefig(fig,path):
    fig.tight_layout(); fig.savefig(str(path)+'.png',dpi=220,bbox_inches='tight')
    fig.savefig(str(path)+'.pdf',bbox_inches='tight'); plt.close(fig)












def surechembl_patent_analysis(lit, directory, out, tc=0.70, n_workers=4):
    """Indexed SureChEMBL search, patent joins, descriptive novelty and figures.

    Unlike a patentability opinion, this is database-relative structural novelty.
    No antiviral claim is inferred from a patent title alone.
    """
    import duckdb
    from FPSim2 import FPSim2Engine
    from matplotlib.colors import Normalize
    directory=Path(directory)
    fps=directory/'fpsim2_fingerprints.h5'
    mapping=directory/'patent_compound_map.parquet'
    patents=directory/'patents.parquet'
    missing=[str(x) for x in (fps,mapping,patents) if not x.exists()]
    if missing: raise FileNotFoundError('SureChEMBL files missing: '+', '.join(missing))
    engine=FPSim2Engine(str(fps))
    hits=[]; scores=[]
    for i,r in enumerate(lit,1):
        result=engine.similarity(r['SMILES'], max(0.0,tc-1e-6), n_workers=n_workers)
        arr=pd.DataFrame({'mol_id':result['mol_id'].astype('int64'), 'Tc':result['coeff'].astype(float)})
        cutoff=np.asarray(tc,dtype=result['coeff'].dtype).item()
        arr=arr[arr.Tc>=cutoff].sort_values('Tc',ascending=False).copy()
        arr['Tc']=arr.Tc.clip(lower=tc)
        # Do not exclude Tc=1: exact matches are essential evidence for novelty assessment.
        scores.append({'Compound_ID':r['ID'],'Group':r['Group'],
            'Patent_MaxTc':float(arr.Tc.max()) if len(arr) else np.nan,
            'Patent_Hits_ge_070':len(arr),
            'Patent_Exact_FP_Matches':int((arr.Tc>=1-1e-9).sum()),
            'Patent_StructuralNovelty_1_minus_MaxTc':1-float(arr.Tc.max()) if len(arr) else np.nan,
            'No_Patent_Hit_Above_Threshold':len(arr)==0})
        if len(arr):
            arr['Compound_ID']=r['ID'];arr['Group']=r['Group'];hits.append(arr)
        print(f'Patent indexed search [{i}/{len(lit)}]: {r["ID"]}: {len(arr)} hits',flush=True)
    hitdf=pd.concat(hits,ignore_index=True) if hits else pd.DataFrame(columns=['mol_id','Tc','Compound_ID','Group'])
    hitdf.to_csv(result_file(out, '02 - indexed matches', 'surechembl_all_hits_Tc_ge_070.csv.gz'),index=False,compression='gzip')
    scoredf=pd.DataFrame(scores)
    scoredf.to_csv(result_file(out, '03 - coverage and scores', 'surechembl_novelty_scores.csv'),index=False)
    if hitdf.empty:
        (result_file(out, '02 - indexed matches', 'surechembl_no_hits.txt')).write_text('No indexed hits at the chosen threshold. This is not proof of patent novelty.')
        return scoredf
    con=bounded_duckdb()
    con.register('hits',hitdf)
    def columns(path):
        return con.execute('DESCRIBE SELECT * FROM read_parquet(?)',[str(path)]).fetchdf()['column_name'].tolist()
    mc=columns(mapping);pc=columns(patents)
    def choose(cols,candidates):
        return next((x for x in candidates if x in cols),None)
    mcomp=choose(mc,['schembl_id','surechembl_id','compound_id','id'])
    mpat=choose(mc,['patent_id','document_id','publication_id','patent'])
    pid=choose(pc,['patent_id','id','document_id','publication_id'])
    pnum=choose(pc,['patent_number','publication_number','patent_no','document_number'])
    ptitle=choose(pc,['title','patent_title'])
    pdate=choose(pc,['priority_date','earliest_priority_date','filing_date','publication_date'])
    if not all((mcomp,mpat,pid,pnum,ptitle)):
        raise ValueError(f'Unrecognized SureChEMBL patent schema. map={mc}, patents={pc}')
    q=lambda x:'"'+x.replace('"','""')+'"'
    expr=lambda col: f'p.{q(col)}' if col else 'NULL'
    # Scan patent mapping only for matching indexed compound IDs, avoiding full materialization.
    sql=f"""WITH matched AS (
      SELECT TRY_CAST(regexp_replace(CAST({q(mcomp)} AS VARCHAR), '[^0-9]', '', 'g') AS BIGINT) AS mol_id,
             CAST({q(mpat)} AS VARCHAR) AS patent_key
      FROM read_parquet(?)
      WHERE TRY_CAST(regexp_replace(CAST({q(mcomp)} AS VARCHAR), '[^0-9]', '', 'g') AS BIGINT)
            IN (SELECT DISTINCT mol_id FROM hits)
    )
    SELECT h.Compound_ID,h."Group",h.mol_id, h.Tc,
           {expr(pnum)} AS Patent_No, {expr(ptitle)} AS Patent_Title,
           {expr(pdate)} AS Patent_Date
    FROM hits h JOIN matched m ON h.mol_id=m.mol_id
    LEFT JOIN read_parquet(?) p
      ON CAST(p.{q(pid)} AS VARCHAR)=m.patent_key"""
    assoc=con.execute(sql,[str(mapping),str(patents)]).fetchdf().drop_duplicates()
    con.close()
    assoc.to_csv(result_file(out, '02 - indexed matches', 'surechembl_compound_patent_associations.csv.gz'),index=False,compression='gzip')
    if assoc.empty: return scoredf
    # Patent title categories are keyword-based context labels, NOT verified biological activity.
    categories={
        'HIV / retrovirus':r'\bhiv\b|retrovir|immunodeficiency|reverse transcriptase',
        'HBV / hepatitis':r'\bhbv\b|hepatitis|\bhcv\b|\bhdv\b',
        'Coronavirus':r'coronavirus|\bsars\b|covid|\bmers\b',
        'Influenza':r'influenza|\bflu\b',
        'Herpesviruses':r'herpes|\bhsv\b|cytomegalo|\bcmv\b',
        'HPV / pox / other DNA':r'papilloma|\bhpv\b|poxvir|adenovir',
        'RSV / respiratory':r'\brsv\b|respiratory syncytial',
        'Flavi / alphaviruses':r'dengue|zika|flavivir|chikungunya|alphavir',
        'Filovirus':r'ebola|filovir|marburg',
        'Viral vector / gene therapy':r'viral vector|gene therapy|\baav\b',
        'Generic antiviral':r'antiviral|anti-viral|virus|viral|virucid'
    }
    def classify(title):
        if pd.isna(title): return []
        return [k for k,pattern in categories.items() if re.search(pattern,str(title),re.I)]
    assoc['Title_Categories']=assoc.Patent_Title.apply(classify)
    assoc['Jurisdiction']=assoc.Patent_No.fillna('').astype(str).str.extract(r'^([A-Za-z]{2})')[0].fillna('Unknown')
    assoc=assoc.dropna(subset=['Patent_No']).copy()
    assoc['Patent_No']=assoc.Patent_No.astype(str)
    if assoc.empty: return scoredf
    # Deduplicate patents by compound, group, and patent number to avoid repeated chemical associations.
    a=assoc.sort_values('Tc',ascending=False).drop_duplicates(['Compound_ID','Patent_No']).copy()
    a['Title_Categories']=a.Title_Categories.apply(lambda x:x if x else ['Unclassified'])
    expanded=a.explode('Title_Categories').rename(columns={'Title_Categories':'Virus_Title_Category'})
    expanded[['Compound_ID','Group','Patent_No','Tc','Virus_Title_Category','Jurisdiction']].to_csv(
        result_file(out, '02 - indexed matches', 'surechembl_patent_title_categories.csv'),index=False)
    # Summary and novelty-aware plots.
    fig,ax=plt.subplots(figsize=(9,5));sns.boxplot(data=scoredf,x='Group',y='Patent_MaxTc',ax=ax)
    ax.axhline(tc,color='black',ls='--',lw=1);ax.set_title('SureChEMBL nearest hit | database-relative novelty')
    savefig(fig,result_file(out, '05 - figures', 'fig_patent_max_similarity_AIM_CM'))
    fig,ax=plt.subplots(figsize=(9,5));sns.boxplot(data=scoredf,x='Group',y='Patent_StructuralNovelty_1_minus_MaxTc',ax=ax)
    ax.set_title('Structural novelty = 1 − nearest patent Tc (detected hits only)')
    savefig(fig,result_file(out, '05 - figures', 'fig_patent_structural_novelty_AIM_CM'))
    counts=expanded.groupby(['Compound_ID','Virus_Title_Category']).Tc.max().unstack()
    order=[r['ID'] for r in lit if r['ID'] in counts.index]
    fig,ax=plt.subplots(figsize=(max(9,len(counts.columns)*.8),max(7,len(order)*.24)))
    sns.heatmap(counts.reindex(order),cmap='YlOrRd',vmin=tc,vmax=1,ax=ax,mask=counts.reindex(order).isna())
    ax.set_title('Maximum Tc by compound and patent-title category (not activity)')
    savefig(fig,result_file(out, '05 - figures', 'fig_patent_virus_title_heatmap'))
    # The original compound-virus network is produced exclusively by
    # make_figure_3() using the curated edges and virus-group tables.
    # Do not create a competing network from title-keyword categories.
    # Ridgeline of similarity scores for compounds with at least one hit.
    ordered=hitdf.groupby('Compound_ID').Tc.max().sort_values(ascending=False).index.tolist()
    from scipy.stats import gaussian_kde
    fig,ax=plt.subplots(figsize=(11,max(7,len(ordered)*.28)))
    xx=np.linspace(tc,1,220)
    for i,cid in enumerate(ordered):
        vals=hitdf.loc[hitdf.Compound_ID==cid,'Tc'].to_numpy()
        if len(vals)>=3 and np.std(vals)>1e-6:
            yy=gaussian_kde(vals)(xx);yy=yy/max(yy.max(),1e-9)*.8
        else:
            yy=np.zeros_like(xx)
            for v in vals: yy+=np.exp(-.5*((xx-v)/.006)**2)
            yy=yy/max(yy.max(),1e-9)*.8
        ax.fill_between(xx,i,i+yy,alpha=.55)
    ax.set_yticks(range(len(ordered)),ordered,fontsize=6);ax.invert_yaxis()
    ax.set_xlabel('Tanimoto similarity');ax.set_title('SureChEMBL similarity ridgeline (Tc ≥ threshold)')
    savefig(fig,result_file(out, '05 - figures', 'fig_patent_similarity_ridgeline'))
    # Sankey: compound -> SureChEMBL ID -> jurisdiction; limit labels for legibility.
    top=assoc.sort_values('Tc',ascending=False).drop_duplicates(['Compound_ID','mol_id','Jurisdiction'])
    top=top.groupby('Compound_ID',group_keys=False).head(5)
    top=top[top.Jurisdiction.isin(['US','WO','EP','CN','JP'])]
    try:
        import plotly.graph_objects as go
        compounds=['C:'+x for x in sorted(top.Compound_ID.unique())]
        molecules=['SCHEMBL'+str(x) for x in sorted(top.mol_id.unique())]
        jurisdictions=['Jurisdiction '+x for x in sorted(top.Jurisdiction.unique())]
        labels=compounds+molecules+jurisdictions;ids={x:i for i,x in enumerate(labels)}
        links1=top[['Compound_ID','mol_id']].drop_duplicates()
        links2=top[['mol_id','Jurisdiction']].drop_duplicates()
        source=[ids['C:'+x] for x in links1.Compound_ID]+[ids['SCHEMBL'+str(x)] for x in links2.mol_id]
        target=[ids['SCHEMBL'+str(x)] for x in links1.mol_id]+[ids['Jurisdiction '+x] for x in links2.Jurisdiction]
        fig=go.Figure(go.Sankey(node=dict(label=labels,pad=8,thickness=10),link=dict(source=source,target=target,value=[1]*len(source))))
        fig.update_layout(title='Compound → SureChEMBL structure → patent jurisdiction (top five hits per compound)',height=max(900,len(compounds)*23))
        fig.write_html(str(result_file(out, '05 - figures', 'fig_patent_sankey.html')))
        try:fig.write_image(str(result_file(out, '05 - figures', 'fig_patent_sankey.png')),scale=2)
        except Exception:pass
    except ImportError:pass
    # Patent counts per compound; an association count is not a count of independent inventions.
    patcounts=assoc.groupby('Compound_ID').Patent_No.nunique().rename('Unique_Patent_Publications')
    scoredf=scoredf.merge(patcounts,left_on='Compound_ID',right_index=True,how='left')
    scoredf.Unique_Patent_Publications=scoredf.Unique_Patent_Publications.fillna(0).astype(int)
    scoredf.to_csv(result_file(out, '03 - coverage and scores', 'surechembl_novelty_scores.csv'),index=False)
    return scoredf


def safe_patent_key(mol):
    """Reject structures without a valid InChIKey; never invent an identity."""
    if mol is None: return None
    if mol.HasProp("_Step6InChIKey"):
        return mol.GetProp("_Step6InChIKey")
    try:
        key = Chem.MolToInchiKey(mol)
        if not key or not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
            raise ValueError("Empty or invalid InChIKey")
        return key
    except Exception as exc:
        safe_patent_key.failures += 1
        if safe_patent_key.failures <= 5 or safe_patent_key.failures % 1000 == 0:
            print(f"[QC] InChIKey failures: {safe_patent_key.failures:,}; {type(exc).__name__}: {exc}", flush=True)
        return None

safe_patent_key.failures = 0


def standardized_patent_mol(raw):
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if not raw: return None
    try:
        mol=Chem.MolFromSmiles(str(raw))
        if mol is None: return None
        mol=rdMolStandardize.LargestFragmentChooser(preferOrganic=True).choose(mol)
        mol=rdMolStandardize.Uncharger().uncharge(mol)
        Chem.SanitizeMol(mol)
        # InChI conversion may fail even after successful sanitization.
        key = safe_patent_key(mol)
        if not key: return None
        mol.SetProp("_Step6InChIKey", key)
        return mol
    except Exception: return None


# Exact disk-backed deduplication; no probabilistic filtering.
import sqlite3, tempfile, os, pickle, hashlib
CACHE_DIR = Path(os.environ.get('STEP6_CACHE', str(Path(__file__).resolve().parent/'Step6_cache')))

def bounded_duckdb():
    import duckdb
    CACHE_DIR.mkdir(parents=True,exist_ok=True)
    con=duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute("SET threads=4")
    con.execute("SET temp_directory='"+str(CACHE_DIR).replace("'","''")+"'")
    return con












# ============================================================================
# Patent landscape visualizations: faithfully adapted from step5_pattents.py
# The threshold is VISUALIZATION ONLY; never used as a DCNS score floor.
# ============================================================================
from collections import defaultdict
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, norm
import matplotlib.gridspec as gridspec
from matplotlib.image import imread
import tempfile, shutil
plt.rcParams['svg.fonttype']='none'
TC_THRESHOLD=0.70
MIN_TC=0.70

def compound_sort_key(name):
    m = re.search(r"\d+", str(name))
    return (int(m.group()) if m else 10**9, str(name))

def normalize_compound(value):
    if pd.isna(value):
        return pd.NA
    value = str(value).strip()
    match = re.fullmatch(r"(?:Compound[\s_-]*|C)?(\d+)", value, flags=re.IGNORECASE)
    if match:
        return f"Compound {int(match.group(1))}"
    return value

def make_figure_s1(df):
    ONLY_COMPOUNDS_ABOVE_THRESHOLD = True
    X_MIN = 0.5
    DOT_SIZE = 45
    CMAP = "plasma"
    ORDER_BY = "number"

    pairs = (df.dropna(subset=["Compound ID", "SCHEMBL ID", "Tc"])
               .groupby(["Compound ID", "SCHEMBL ID"], as_index=False)["Tc"].median())

    best_tc = pairs.groupby("Compound ID")["Tc"].max()
    if ONLY_COMPOUNDS_ABOVE_THRESHOLD:
        keep = best_tc[best_tc >= TC_THRESHOLD].index
        pairs = pairs[pairs["Compound ID"].isin(keep)].copy()
        best_tc = best_tc.loc[keep]

    if pairs.empty:
        raise ValueError("No data to plot for S1.")

    if ORDER_BY == "number":
        order = sorted(best_tc.index, key=compound_sort_key)
    else:
        order = pairs.groupby("Compound ID")["Tc"].median().sort_values().index.tolist()

    row = {name: i for i, name in enumerate(order)}
    pairs["y"] = pairs["Compound ID"].map(row)

    sns.set_theme(style="white", context="paper")
    fig, ax = plt.subplots(figsize=(12, max(8, min(40, len(order) * 0.28))))

    for i in range(len(order)):
        ax.axhline(i, color="#eeeeee", lw=0.6, zorder=0)

    ax.axvline(TC_THRESHOLD, color="#444444", ls="--", lw=0.9, zorder=1,
               label=f"Tc = {TC_THRESHOLD:.2f}")

    sc = ax.scatter(
        pairs["Tc"], pairs["y"],
        c=pairs["Tc"], cmap=CMAP, vmin=X_MIN, vmax=1.0,
        s=DOT_SIZE, alpha=0.85,
        edgecolors="white", linewidths=0.5, zorder=3
    )

    labels = [f"{n} ({best_tc[n]:.3f})" for n in order]
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(X_MIN, 1.005)
    ax.set_xticks(np.arange(X_MIN, 1.001, 0.05))
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("Tanimoto Similarity", fontsize=11)
    ax.set_ylabel("Compound ID (best Tc)", fontsize=11)
    title = ("Individual Compound-SCHEMBL similarity scores"
             + (f" | compounds with Tc >= {TC_THRESHOLD:.2f} (n = {len(order)})"
                if ONLY_COMPOUNDS_ABOVE_THRESHOLD else ""))
    ax.set_title(title, fontsize=12, fontweight="bold")

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Tanimoto Similarity", fontsize=10)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, title

def make_figure_s3(df):
    ONLY_ABOVE_THRESHOLD = True

    pairs = (df.dropna(subset=["Compound ID", "SCHEMBL ID", "Tc"])
               .groupby(["Compound ID", "SCHEMBL ID"], as_index=False)["Tc"].median())

    best_tc = pairs.groupby("Compound ID")["Tc"].max()
    selected = best_tc[best_tc >= TC_THRESHOLD]
    order = sorted(selected.index, key=compound_sort_key)

    if not order:
        raise ValueError(f"No compounds with Tc >= {TC_THRESHOLD}")

    if ONLY_ABOVE_THRESHOLD:
        x_min = TC_THRESHOLD
    else:
        all_scores = pairs.loc[pairs["Compound ID"].isin(order), "Tc"]
        x_min = max(0.0, np.floor((all_scores.min() - 0.02) * 20) / 20)

    xx = np.linspace(x_min, 0.999, 500)
    fig, ax = plt.subplots(figsize=(11, max(6, len(order) * 0.45)))

    for y, name in enumerate(order[::-1]):
        scores = pairs.loc[pairs["Compound ID"] == name, "Tc"].to_numpy()
        if ONLY_ABOVE_THRESHOLD:
            scores = scores[scores >= TC_THRESHOLD]

        if len(scores) >= 3 and np.std(scores) > 1e-5:
            density = gaussian_kde(scores, bw_method=0.4)(xx)
        else:
            density = norm.pdf(xx, loc=scores.mean(), scale=0.025)

        density = density / density.max() if density.max() else density
        ax.fill_between(xx, y, y + density * 0.85, alpha=0.6)
        ax.plot(xx, y + density * 0.85, lw=0.8)

    if not ONLY_ABOVE_THRESHOLD:
        ax.axvline(TC_THRESHOLD, color="red", ls="--", lw=0.9,
                   label=f"Tc = {TC_THRESHOLD:.2f}")
        ax.legend(loc="lower left", frameon=False)

    labels = [f"{n} ({best_tc[n]:.3f})" for n in order[::-1]]
    title = (f"Ridgeline distributions by compound | All compounds with Tc >= {TC_THRESHOLD:.2f} "
             f"(n = {len(order)})")
    ax.set(yticks=np.arange(len(order)) + 0.4, yticklabels=labels,
           xlim=(x_min, 1), xlabel="Tanimoto Similarity", title=title)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig, title

def make_figure_s2(edges, groups):
    ORDER_BY = "number"

    edges = edges[edges["Tc max"] >= TC_THRESHOLD].dropna(
        subset=["Compound", "Virus group", "Tc max"]
    )
    edges = edges.groupby(["Compound", "Virus group"], as_index=False).agg({"Tc max": "max"})

    compounds = sorted(edges["Compound"].unique(), key=compound_sort_key)

    available_groups = set(edges["Virus group"])
    virus_groups = [
        g for g in groups["Virus group"].dropna().unique() if g in available_groups
    ]
    virus_groups += sorted(available_groups - set(virus_groups))

    if not virus_groups:
        raise ValueError(f"No virus-group links with Tc >= {TC_THRESHOLD}.")

    matrix = (
        edges.pivot(index="Compound", columns="Virus group", values="Tc max")
        .reindex(index=compounds, columns=virus_groups)
    )

    if ORDER_BY == "tc":
        order = (
            matrix.assign(_n=matrix.notna().sum(axis=1), _best=matrix.max(axis=1))
            .sort_values(["_n", "_best"], ascending=False)
            .index
        )
        matrix = matrix.loc[order]
        compounds = list(order)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig_width = max(12, len(virus_groups) * 0.95)
    fig_height = max(9, len(compounds) * 0.30)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    masked = np.ma.masked_invalid(matrix.to_numpy(dtype=float))
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#eeeeee")

    im = ax.imshow(masked, cmap=cmap, vmin=TC_THRESHOLD, vmax=1.0,
                   aspect="auto", interpolation="nearest")

    ax.set_xticks(np.arange(len(virus_groups)))
    ax.set_xticklabels(virus_groups, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(compounds)))
    ax.set_yticklabels(compounds, fontsize=8)

    ax.set_xticks(np.arange(-0.5, len(virus_groups), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(compounds), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlabel("Virus group", fontsize=11)
    ax.set_ylabel(f"Compounds (n = {len(compounds)})", fontsize=11)
    title = (f"Tanimoto Similarity Heatmap\n"
             f"Compounds with Tc >= {TC_THRESHOLD} | Compound-Virus Group Associations")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=15)

    fig.colorbar(im, ax=ax, label="Maximum Tanimoto similarity", shrink=0.5)
    fig.tight_layout()
    return fig, title

def make_figure_4(df):
    MAX_SCHEMBL_PER_COMPOUND = 3
    MAX_PATENTS_PER_PAIR = None
    LABEL_SCHEMBL = 100
    MIN_NODE_FRAC = 0.012
    SQRT_SCALE = True
    TC_DECIMALS = 3

    pairs = (df.dropna(subset=["Compound ID", "SCHEMBL ID", "Tc"])
             .groupby(["Compound ID", "SCHEMBL ID"], as_index=False)["Tc"].median())
    pairs = pairs[pairs["Tc"] >= TC_THRESHOLD].copy()
    if pairs.empty:
        raise ValueError(f"No compound-SCHEMBL pairs with Tc >= {TC_THRESHOLD}")

    pairs_sorted = pairs.sort_values(["Compound ID", "Tc", "SCHEMBL ID"],
                                     ascending=[True, False, True])
    top_pairs = (pairs_sorted.groupby("Compound ID", group_keys=False)
                 .head(MAX_SCHEMBL_PER_COMPOUND) if MAX_SCHEMBL_PER_COMPOUND else pairs_sorted)

    trips = (df[["Compound ID", "SCHEMBL ID", "Patent No"]]
             .dropna().drop_duplicates()
             .merge(top_pairs[["Compound ID", "SCHEMBL ID"]],
                    on=["Compound ID", "SCHEMBL ID"], how="inner"))

    if MAX_PATENTS_PER_PAIR:
        trips = (trips.sort_values(["Compound ID", "SCHEMBL ID", "Patent No"])
                 .groupby(["Compound ID", "SCHEMBL ID"], group_keys=False)
                 .head(MAX_PATENTS_PER_PAIR))

    selected = sorted(top_pairs["Compound ID"].unique(), key=compound_sort_key)
    trips["Patent jurisdiction"] = trips["Patent No"].str.split("-").str[0]

    best_tc = top_pairs.groupby("Compound ID")["Tc"].max().to_dict()
    patents_per_jur = trips.groupby("Patent jurisdiction")["Patent No"].nunique().to_dict()
    patents_per_comp = trips.groupby("Compound ID")["Patent No"].nunique().to_dict()
    patents_per_struct = trips.groupby("SCHEMBL ID")["Patent No"].nunique().to_dict()

    def node_label(stage, name):
        if stage == 0:
            return f"{name} ({patents_per_comp[name]}) | Tc {best_tc[name]:.{TC_DECIMALS}f}"
        if stage == 1:
            return f"{name} ({patents_per_struct[name]})"
        return f"{name} ({patents_per_jur[name]})"

    columns = ["Compound ID", "SCHEMBL ID", "Patent jurisdiction"]
    flows = [trips.groupby(columns[i:i + 2]).size().to_dict() for i in (0, 1)]
    counts = [trips[col].value_counts() for col in columns]

    compound_order = sorted(counts[0].index, key=compound_sort_key)
    compound_index = {c: i for i, c in enumerate(compound_order)}
    structure_order = sorted(counts[1].index, key=lambda s: (
        np.average([compound_index[c] for (c, ss), n in flows[0].items() if ss == s],
                   weights=[n for (c, ss), n in flows[0].items() if ss == s]), str(s)))
    structure_index = {s: i for i, s in enumerate(structure_order)}
    jurisdiction_order = sorted(counts[2].index, key=lambda p: (
        np.average([structure_index[s] for (s, pp), n in flows[1].items() if pp == p],
                   weights=[n for (s, pp), n in flows[1].items() if pp == p]), str(p)))

    orders = [list(reversed(compound_order)),
              list(reversed(structure_order)),
              list(reversed(jurisdiction_order))]

    def transform(n):
        return np.sqrt(n) if SQRT_SCALE else float(n)

    gap = 0.006
    positions = []
    for col_counts, order in zip(counts, orders):
        raw = {name: transform(int(col_counts[name])) for name in order}
        usable = 1.0 - gap * (len(order) - 1)
        total = sum(raw.values())
        heights = {name: max(raw[name] / total * usable, MIN_NODE_FRAC) for name in order}
        s = sum(heights.values())
        if s > usable:
            heights = {k: v * usable / s for k, v in heights.items()}
        cursor = (1 - (sum(heights.values()) + gap * (len(order) - 1))) / 2
        pos = {}
        for name in order:
            pos[name] = (cursor, heights[name])
            cursor += heights[name] + gap
        positions.append(pos)

    palette = plt.get_cmap("tab20")
    compound_colors = {c: palette(i % 20) for i, c in enumerate(compound_order)}
    colors = [compound_colors,
              {s: "#e3a14c" for s in structure_order},
              {p: "#8065a5" for p in jurisdiction_order}]

    n_comp, n_struct = len(compound_order), len(structure_order)
    fig_height = max(12, n_comp * 0.32, n_struct * 0.16)
    comp_fs = float(np.clip(fig_height / n_comp * 22, 6.0, 9.5))

    fig, ax = plt.subplots(figsize=(17, fig_height))

    out_cursor = [defaultdict(float) for _ in range(3)]
    in_cursor = [defaultdict(float) for _ in range(3)]
    node_out_total = [defaultdict(float) for _ in range(2)]
    node_in_total = [defaultdict(float) for _ in range(3)]
    for stage, mapping in enumerate(flows):
        for (s, t), n in mapping.items():
            node_out_total[stage][s] += n
            node_in_total[stage + 1][t] += n

    for stage, mapping in enumerate(flows):
        for (source, target), n in sorted(
                mapping.items(),
                key=lambda kv: (orders[stage].index(kv[0][0]),
                                orders[stage + 1].index(kv[0][1]))):
            sh = positions[stage][source][1] * n / node_out_total[stage][source]
            th = positions[stage + 1][target][1] * n / node_in_total[stage + 1][target]
            sy = positions[stage][source][0] + out_cursor[stage][source]
            ty = positions[stage + 1][target][0] + in_cursor[stage + 1][target]
            out_cursor[stage][source] += sh
            in_cursor[stage + 1][target] += th
            x0, x1 = stage + 0.055, stage + 0.945
            dx = x1 - x0
            verts = [(x0, sy), (x0 + dx * .46, sy), (x1 - dx * .46, ty), (x1, ty),
                     (x1, ty + th), (x1 - dx * .46, ty + th), (x0 + dx * .46, sy + sh),
                     (x0, sy + sh), (x0, sy)]
            codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                     MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                     MplPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MplPath(verts, codes),
                                   facecolor=colors[0][source] if stage == 0 else colors[1][source],
                                   edgecolor="none", alpha=0.30 if stage == 0 else 0.22))

    if LABEL_SCHEMBL:
        labeled_struct = set(counts[1].sort_values(ascending=False).head(LABEL_SCHEMBL).index)
    else:
        labeled_struct = set(structure_order)

    for stage, order in enumerate(orders):
        for name in order:
            y, height = positions[stage][name]
            ax.add_patch(Rectangle((stage - 0.055, y), 0.11, height,
                                   facecolor=colors[stage][name],
                                   edgecolor="white", linewidth=0.3))
            if stage == 1 and name not in labeled_struct:
                continue
            fs = comp_fs if stage == 0 else (6.5 if stage == 1 else 9)
            ax.text(stage + 0.08, y + height / 2, node_label(stage, name),
                    ha="left", va="center", fontsize=fs, color="#333333")

    for x, t in enumerate((f"COMPOUNDS (Tc >= {TC_THRESHOLD:.2f}, n = {n_comp})",
                           f"SCHEMBL STRUCTURES (n = {n_struct})",
                           "PATENT JURISDICTION")):
        ax.text(x, 1.045, t, ha="center", va="center", fontsize=11, fontweight="bold")

    note = ("Node height ~ sqrt(unique associations)" if SQRT_SCALE
            else "Node height = number of unique associations")
    ax.text(1, -0.045, note + "; labels show best Tc and unique patents",
            ha="center", fontsize=9)
    title = f"Compound -> SCHEMBL -> Patent jurisdiction | All compounds with Tc >= {TC_THRESHOLD:.2f}"
    ax.set(xlim=(-0.14, 2.58), ylim=(-0.07, 1.09), title=title)
    ax.axis("off")
    fig.tight_layout()
    return fig, title

def make_figure_5(df):
    MAX_SCHEMBL_PER_COMPOUND = 5
    MAX_PATENTS_PER_SCHEMBL = 10
    LABEL_SCHEMBL = None
    LABEL_PATENTS = 1500

    def take_top(df_sorted, group_col, n):
        if n:
            return df_sorted.groupby(group_col, group_keys=False).head(n)
        return df_sorted

    pairs = (df.dropna(subset=["Compound ID", "SCHEMBL ID", "Tc"])
             .groupby(["Compound ID", "SCHEMBL ID"], as_index=False)["Tc"].median())
    pairs = pairs[pairs["Tc"] >= TC_THRESHOLD].copy()

    compound_scores = pairs.groupby("Compound ID")["Tc"].max().sort_values(ascending=False)
    top_compounds = sorted(compound_scores.index.tolist(), key=compound_sort_key)

    if not top_compounds:
        raise ValueError(f"No compounds with Tc >= {TC_THRESHOLD}.")

    pairs_sorted = pairs.sort_values(["Compound ID", "Tc", "SCHEMBL ID"],
                                     ascending=[True, False, True])
    top_pairs = take_top(pairs_sorted, "Compound ID", MAX_SCHEMBL_PER_COMPOUND).copy()

    patent_data = (df[["Compound ID", "SCHEMBL ID", "Patent No"]]
                   .dropna().drop_duplicates()
                   .merge(top_pairs[["Compound ID", "SCHEMBL ID"]],
                          on=["Compound ID", "SCHEMBL ID"], how="inner"))

    patent_rank = (patent_data.groupby(["SCHEMBL ID", "Patent No"])["Compound ID"]
                   .nunique().reset_index(name="Frequency")
                   .sort_values(["SCHEMBL ID", "Frequency", "Patent No"],
                                ascending=[True, False, True]))
    selected_patents = take_top(patent_rank, "SCHEMBL ID", MAX_PATENTS_PER_SCHEMBL).copy()

    G = nx.Graph()
    for compound in top_compounds:
        G.add_node("C:" + compound)
    for compound, schembl in top_pairs[["Compound ID", "SCHEMBL ID"]].itertuples(index=False, name=None):
        G.add_edge("C:" + compound, "S:" + schembl)
    for schembl, patent in selected_patents[["SCHEMBL ID", "Patent No"]].itertuples(index=False, name=None):
        G.add_edge("S:" + schembl, "P:" + patent)

    compound_nodes = ["C:" + c for c in top_compounds]
    schembl_nodes = sorted(n for n in G if n.startswith("S:"))
    patent_nodes = sorted(n for n in G if n.startswith("P:"))

    RADII = {"C": 1.5, "S": 2.5, "P": 3.5}
    angle = {}

    for i, node in enumerate(compound_nodes):
        angle[node] = 2 * np.pi * i / len(compound_nodes)

    def circular_mean(values):
        if not values:
            return 0.0
        return float(np.arctan2(np.mean(np.sin(values)), np.mean(np.cos(values))) % (2 * np.pi))

    def place_ring(nodes):
        keyed = sorted(nodes, key=lambda n: (
            circular_mean([angle[v] for v in G.neighbors(n) if v in angle]), n))
        for i, node in enumerate(keyed):
            angle[node] = 2 * np.pi * i / len(keyed)
        return keyed

    schembl_nodes = place_ring(schembl_nodes)
    patent_nodes = place_ring(patent_nodes)
    groups = [compound_nodes, schembl_nodes, patent_nodes]

    positions = {}
    for node, a in angle.items():
        r = RADII[node[0]]
        positions[node] = (r * np.cos(a), r * np.sin(a))

    schembl_importance = sorted(schembl_nodes,
                                key=lambda n: (-sum(v.startswith("C:") for v in G.neighbors(n)), n))
    patent_importance = sorted(patent_nodes, key=lambda n: (-G.degree(n), n))
    labeled_schembl = set(schembl_importance[:LABEL_SCHEMBL] if LABEL_SCHEMBL else [])
    labeled_patents = set(patent_importance[:LABEL_PATENTS] if LABEL_PATENTS else [])

    sns.set_theme(style="white", context="paper")
    fig, ax = plt.subplots(figsize=(18, 18))
    ax.set_aspect("equal")
    colors = ["#2c7a91", "#e2a355", "#8e6dac"]

    theta = np.linspace(0, 2 * np.pi, 400)
    for r in RADII.values():
        ax.plot(r * np.cos(theta), r * np.sin(theta), color="#dddddd", lw=0.6, zorder=0)

    def segments(edge_list):
        return [[positions[u], positions[v]] for u, v in edge_list]

    compound_edges = [(u, v) for u, v in G.edges() if u.startswith("C:") or v.startswith("C:")]
    patent_edges = [(u, v) for u, v in G.edges() if u.startswith("P:") or v.startswith("P:")]

    ax.add_collection(LineCollection(segments(compound_edges), colors="#2c7a91",
                                     linewidths=0.7, alpha=0.35, zorder=1))
    ax.add_collection(LineCollection(segments(patent_edges), colors="#8e6dac",
                                     linewidths=0.4, alpha=0.20, zorder=1))

    node_size = {"C": 38, "S": 14, "P": 6}
    for nodes, color in zip(groups, colors):
        xy = np.array([positions[n] for n in nodes])
        ax.scatter(xy[:, 0], xy[:, 1],
                   s=[node_size[n[0]] + min(G.degree(n), 15) * 1.5 for n in nodes],
                   c=color, linewidths=0, zorder=3)

    def radial_label(node, offset, fontsize, color, inward=False):
        a = angle[node]
        r = RADII[node[0]] + (-offset if inward else offset)
        x, y = r * np.cos(a), r * np.sin(a)
        on_right = np.cos(a) >= 0
        rot = np.degrees(a) if on_right else np.degrees(a) + 180
        ha = ("right" if on_right else "left") if inward else ("left" if on_right else "right")
        ax.text(x, y, node[2:], rotation=rot, rotation_mode="anchor",
                ha=ha, va="center", fontsize=fontsize, color=color, zorder=4)

    for node in compound_nodes:
        radial_label(node, 0.06, 7.0, "#234350", inward=True)
    for node in schembl_nodes:
        if node in labeled_schembl:
            radial_label(node, 0.06, 6.0, "#8a5b20")
    for node in patent_nodes:
        if node in labeled_patents:
            radial_label(node, 0.08, 6.0, "#664b80")

    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[0],
               markersize=9, label=f"Compounds (Tc >= {TC_THRESHOLD:.2f}, n = {len(compound_nodes)}) - inner ring"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[1],
               markersize=7, label=f"SCHEMBL structures (n = {len(schembl_nodes)}) - middle ring"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[2],
               markersize=5, label=f"Patents (n = {len(patent_nodes)}) - outer ring"),
    ], loc="upper left", frameon=False, fontsize=11)

    title = (f"Compound-SCHEMBL-Patent Network\n"
             f"All Compounds with Tanimoto Similarity >= {TC_THRESHOLD:.2f}")
    ax.set_title(title, fontsize=14, fontweight="bold")
    lim = RADII["P"] + 1.0
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axis("off")
    fig.tight_layout()
    return fig, title

def make_figure_s4(df, edges):
    pairs = (df.dropna(subset=["Compound ID", "SCHEMBL ID", "Tc"])
             .groupby(["Compound ID", "SCHEMBL ID"], as_index=False)["Tc"].max())
    qualifying_pairs = pairs[pairs["Tc"] >= TC_THRESHOLD].copy()
    compounds = sorted(qualifying_pairs["Compound ID"].unique().tolist(), key=compound_sort_key)

    if not compounds:
        raise ValueError(f"No compounds have Tanimoto similarity >= {TC_THRESHOLD}.")

    edges = edges[edges["Compound"].isin(compounds)].copy()
    edges = edges[edges["Tc max"] >= TC_THRESHOLD].dropna(
        subset=["Compound", "Virus group", "Tc max"]
    )
    edges = edges.groupby(["Compound", "Virus group"], as_index=False)["Tc max"].max()

    virus_groups = sorted(edges["Virus group"].unique().tolist())
    if not virus_groups:
        raise ValueError("No qualifying virus-group associations found.")

    membership_df = (pd.crosstab(edges["Compound"], edges["Virus group"])
                     .reindex(index=compounds, columns=virus_groups, fill_value=0)
                     .gt(0))
    membership = membership_df.to_numpy(dtype=np.int64)

    intersection = membership @ membership.T
    sizes = membership.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - intersection
    jaccard = np.divide(intersection.astype(float), union,
                        out=np.full(intersection.shape, np.nan, dtype=float),
                        where=union > 0)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    n_compounds = len(compounds)
    fig_size = max(11, min(30, n_compounds * 0.38))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    masked = np.ma.masked_invalid(jaccard)

    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1,
                   interpolation="nearest", aspect="equal")

    ax.set_xticks(np.arange(n_compounds))
    ax.set_xticklabels(compounds, rotation=90, fontsize=7 if n_compounds > 40 else 8)
    ax.set_yticks(np.arange(n_compounds))
    ax.set_yticklabels(compounds, fontsize=7 if n_compounds > 40 else 8)

    ax.set_xticks(np.arange(-0.5, n_compounds, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_compounds, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.35)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlabel("Compound", fontsize=11)
    ax.set_ylabel("Compound", fontsize=11)
    title = ("Compound Overlap Heatmap\n"
             "All Compounds with Tanimoto Similarity >= 0.7\n"
             "Shared Virus Groups (Jaccard Similarity)")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=15)

    fig.colorbar(im, ax=ax, label="Jaccard similarity of connected virus groups", shrink=0.80)
    fig.tight_layout()
    return fig, title

def make_figure_3(df, edges, groups):
    SHOW_ISOLATED = False
    COMPOUND_NODE_SIZE = 1150
    COMPOUND_LABEL_SIZE = 14

    colors = {
        "HIV / retrovirus": "#f46527",
        "Generic antiviral (unspecified virus)": "#bebebe",
        "Coronavirus": "#8078b5",
        "HBV / other hepatitis": "#82bce0",
        "Herpesviruses": "#d76476",
        "Viral vector / gene therapy": "#888888",
        "HPV / pox / other DNA": "#29c4d6",
        "HCV": "#388cc6",
        "Influenza": "#39a867",
        "RSV / respiratory": "#b59b65",
        "Flavi / alphaviruses": "#f4c35c",
        "Filovirus / other hemorrhagic": "#a4605a",
    }

    anchors = {
        "HIV / retrovirus": (1.15, -0.07),
        "Generic antiviral (unspecified virus)": (0.97, -0.58),
        "Coronavirus": (-0.82, 0.70),
        "HBV / other hepatitis": (0.57, 0.69),
        "Herpesviruses": (-1.27, 0.30),
        "Viral vector / gene therapy": (0.56, -0.91),
        "HPV / pox / other DNA": (-0.16, -0.99),
        "HCV": (1.02, 0.30),
        "Influenza": (-0.16, 0.78),
        "RSV / respiratory": (-1.43, -0.07),
        "Flavi / alphaviruses": (-1.26, -0.58),
        "Filovirus / other hemorrhagic": (-0.79, -0.90),
    }

    # All scored compounds
    scored = df.dropna(subset=["Compound ID", "SCHEMBL ID", "Tc"])
    all_compounds = sorted(
        {normalize_compound(c) for c in scored["Compound ID"].unique()},
        key=compound_sort_key
    )

    # Filter edges
    edges_f = edges[edges["Tc max"] >= MIN_TC].dropna(
        subset=["Compound", "Virus group", "Tc max"]
    )
    edges_f = edges_f.groupby(["Compound", "Virus group"], as_index=False)["Tc max"].max()

    all_compounds = sorted(set(all_compounds) | set(edges_f["Compound"]), key=compound_sort_key)
    represented = set(edges_f["Compound"])

    if SHOW_ISOLATED:
        compound_nodes = all_compounds
    else:
        compound_nodes = [c for c in all_compounds if c in represented]

    # Patent counts
    patent_col = next((c for c in groups.columns if c.startswith("Patents")), None)
    if patent_col is None:
        raise ValueError("Virus group nodes table has no Patents column.")
    groups[patent_col] = pd.to_numeric(groups[patent_col], errors="coerce").fillna(0)
    group_patents = groups.groupby("Virus group")[patent_col].max().to_dict()

    # Build graph
    G = nx.Graph()
    for compound in compound_nodes:
        G.add_node(compound, node_type="compound")

    for compound, group, tc in edges_f[["Compound", "Virus group", "Tc max"]].itertuples(index=False, name=None):
        G.add_node(group, node_type="virus_group")
        G.add_edge(compound, group, tc=float(tc))

    group_nodes = sorted(edges_f["Virus group"].unique().tolist())
    unknown_groups = set(group_nodes) - set(anchors)
    if unknown_groups:
        raise ValueError(f"Unexpected virus groups: {sorted(unknown_groups)}")

    # Layout
    rng = np.random.default_rng(SEED)
    starting = {g: np.array(anchors[g], dtype=float) for g in group_nodes}

    for compound in compound_nodes:
        adjacent = list(G.neighbors(compound))
        if adjacent:
            center = np.mean([starting[g] for g in adjacent], axis=0)
            starting[compound] = center * (0.50 if len(adjacent) > 2 else 1.15) + rng.normal(0, 0.09, 2)
        else:
            starting[compound] = np.array([-1.65, 1.15]) + rng.normal(0, 0.05, 2)

    pos = nx.spring_layout(G, pos=starting, fixed=group_nodes if group_nodes else None,
                           seed=SEED, iterations=350, k=0.36, weight=None)

    for compound in compound_nodes:
        if G.degree(compound) >= 4:
            pos[compound] = 0.75 * pos[compound] + 0.25 * np.array([0.0, -0.05])

    isolated = [c for c in compound_nodes if G.degree(c) == 0]
    N_COLS = 8
    for i, compound in enumerate(isolated):
        pos[compound] = np.array([-1.65 + 0.14 * (i % N_COLS), 1.20 + 0.14 * (i // N_COLS)])

    # Draw
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(20, 15))
    fig.patch.set_facecolor("white")

    for compound, group, tc in edges_f.sort_values("Tc max")[["Compound", "Virus group", "Tc max"]].itertuples(index=False, name=None):
        if compound not in G or group not in G:
            continue
        strength = np.clip((float(tc) - MIN_TC) / (1 - MIN_TC), 0, 1)
        nx.draw_networkx_edges(G, pos, edgelist=[(compound, group)], ax=ax,
                               width=1.3 + 4.5 * strength,
                               edge_color=[colors[group]],
                               alpha=0.50 + 0.45 * strength)

    nx.draw_networkx_nodes(G, pos, nodelist=compound_nodes, ax=ax,
                           node_shape="o", node_color="#24314e",
                           node_size=COMPOUND_NODE_SIZE, edgecolors="white", linewidths=0.8)

    for compound in compound_nodes:
        x, y = pos[compound]
        m = re.search(r"\d+", compound)
        label = f"C{m.group()}" if m else compound
        ax.text(x, y, label, ha="center", va="center",
                fontsize=COMPOUND_LABEL_SIZE if len(label) <= 3 else COMPOUND_LABEL_SIZE - 2,
                fontweight="bold", color="white", zorder=10)

    patent_counts = np.array([float(group_patents.get(g, 0)) for g in group_nodes], dtype=float)
    if len(patent_counts):
        max_patents = max(float(patent_counts.max()), 1.0)
        sizes = 650 + 1900 * np.sqrt(patent_counts / max_patents)
        nx.draw_networkx_nodes(G, pos, nodelist=group_nodes, ax=ax,
                               node_shape="D",
                               node_color=[colors[g] for g in group_nodes],
                               node_size=sizes, edgecolors="#202020", linewidths=1.2, alpha=0.97)

    for group in group_nodes:
        x, y = pos[group]
        direction = -1 if y < -0.48 else 1
        ax.annotate(f"{group}\n({int(group_patents.get(group, 0)):,} patents)",
                    (x, y), xytext=(0, 23 * direction), textcoords="offset points",
                    ha="center", va="center", fontsize=9, fontweight="bold", zorder=11)

    xy = np.array(list(pos.values()), dtype=float)
    ax.set_xlim(xy[:, 0].min() - 0.35, xy[:, 0].max() + 0.35)
    ax.set_ylim(xy[:, 1].min() - 0.35, xy[:, 1].max() + 0.35)
    ax.axis("off")
    fig.tight_layout(pad=1.5)

    title = f"Compound-Virus Group Network (Tc >= {MIN_TC:.2f})"
    return fig, title






# ORIGINAL VISUALIZATION PIPELINE: copied verbatim from the supplied script.
# Only the function name main -> generate_original_figures is changed to avoid conflict.
def safe_save(fig, target, **kw):
    try:
        fig.savefig(target, **kw)
        if target.suffix == ".svg": fig.savefig(target.with_suffix(".pdf"), **kw)
        print("Saved:", target)
    except OSError as e:
        print(f"Could not write {target}\n  -> {e}")
        fallback = Path(tempfile.gettempdir()) / target.name
        fig.savefig(fallback, **kw)
        print("Saved instead to:", fallback)
        try:
            shutil.copy(fallback, target)
        except OSError as e2:
            print("Copy to target failed too:", e2)

def load_surechembl():
    # The files are now in the subdirectory "surechembl"
    path = LEGACY_DIR / "005 - surechembl search.csv.gz"
    df = pd.read_csv(path, compression="gzip")
    df.columns = df.columns.str.strip()
    for col in ("Compound ID", "SCHEMBL ID", "Patent No"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().replace("", pd.NA)

    if "Tanimoto Similarity" in df.columns:
        df["Tc"] = pd.to_numeric(df["Tanimoto Similarity"], errors="coerce")
    elif "Tanimoto distance" in df.columns:
        df["Tc"] = 1 - pd.to_numeric(df["Tanimoto distance"], errors="coerce")
    else:
        raise ValueError("Tanimoto score column not found.")
    return df

def load_edges_and_groups():
    edges = pd.read_csv(LEGACY_DIR / "010 - edges.csv.gz", compression="gzip")
    groups = pd.read_csv(LEGACY_DIR / "020 - virus group nodes.csv.gz", compression="gzip")
    edges.columns = edges.columns.str.strip()
    groups.columns = groups.columns.str.strip()

    edges["Compound"] = edges["Compound"].map(normalize_compound).astype("string")
    edges["Virus group"] = edges["Virus group"].astype("string").str.strip()
    groups["Virus group"] = groups["Virus group"].astype("string").str.strip()
    edges["Tc max"] = pd.to_numeric(edges["Tc max"], errors="coerce")
    return edges, groups

def generate_original_figures():
    print("Loading data...")
    df = load_surechembl()
    edges, groups = load_edges_and_groups()

    # ---------- 6 main figures ----------
    makers = [
        ("Figure_S1_dot_plot",               lambda: make_figure_s1(df)),
        ("Figure_S3_ridgeline_plot",         lambda: make_figure_s3(df)),
        ("Figure_S2_tanimoto_heatmap",       lambda: make_figure_s2(edges, groups)),
        ("Figure_4_sankey_diagram",          lambda: make_figure_4(df)),
        ("Figure_5_network_graph",           lambda: make_figure_5(df)),
        ("Figure_S4_compound_overlap_heatmap", lambda: make_figure_s4(df, edges)),
    ]

    figures = []
    titles = []

    print("\nGenerating the 6 individual figures...")
    for name, maker in makers:
        print(f"  → {name}")
        fig, title = maker()
        figures.append(fig)
        titles.append(title)

        out_png = OUTPUT_DIR / f"{name}.png"
        out_svg = OUTPUT_DIR / f"{name}.svg"
        safe_save(fig, out_png, dpi=300, bbox_inches="tight", facecolor="white")
        safe_save(fig, out_svg, bbox_inches="tight", facecolor="white")

    # ---------- Figure 3 (separate) ----------
    print("\nGenerating Figure 3 (compound-virus network)...")
    fig3, title3 = make_figure_3(df, edges, groups)
    out3_png = OUTPUT_DIR / "Figure_3_compound_virus_network.png"
    out3_svg = OUTPUT_DIR / "Figure_3_compound_virus_network.svg"
    safe_save(fig3, out3_png, dpi=600, bbox_inches="tight", facecolor="white")
    safe_save(fig3, out3_svg, bbox_inches="tight", facecolor="white")
    plt.close(fig3)

    # ---------- Combined 2×3 figure ----------
    print("\nCreating combined 2×3 figure...")

    tmp_dir = Path(tempfile.mkdtemp())
    tmp_pngs = []
    for i, fig in enumerate(figures):
        tmp_path = tmp_dir / f"panel_{i}.png"
        fig.savefig(tmp_path, dpi=200, bbox_inches="tight", facecolor="white")
        tmp_pngs.append(tmp_path)
        plt.close(fig)

    images = [imread(p) for p in tmp_pngs]

    fig = plt.figure(figsize=(30, 20), facecolor="white")
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.05, hspace=0.14,
                           left=0.02, right=0.98, top=0.92, bottom=0.03)

    panel_labels = ["A", "B", "C", "D", "E", "F"]

    for idx, (img, title) in enumerate(zip(images, titles)):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(img)
        ax.axis("off")
        full_title = f"{panel_labels[idx]}.  {title}"
        ax.set_title(full_title, fontsize=13, fontweight="bold",
                     loc="left", pad=10, color="black")

    out_png = OUTPUT_DIR / "step5_pattents_composite.png"
    out_svg = OUTPUT_DIR / "step5_pattents_composite.svg"
    fig.savefig(out_png, dpi=250, bbox_inches="tight", facecolor="white")
    fig.savefig(out_svg, bbox_inches="tight", facecolor="white")
    fig.savefig(out_svg.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\nAll files saved in: {OUTPUT_DIR}")
    print("  - 6 individual figures")
    print("  - Figure 3 (compound-virus network) – separate")
    print("  - Combined 2×3 figure with A–F labels")
    print("\nDone.")







def original_coverage(lit, directory, out):
    from FPSim2 import FPSim2Engine
    viral=load_surechembl()
    def key(x):
        m=re.fullmatch(r'(?:Compound[ _-]*|C)?(\d+)',str(x).strip(),re.I)
        return str(int(m.group(1))) if m else str(x).strip()
    viral['query_key']=viral['Compound ID'].map(key)
    best=viral.groupby('query_key').Tc.max()
    all_matches=pd.read_csv(LEGACY_DIR/'legacy_all_patent_matches.csv.gz')
    all_best=all_matches.assign(query_key=all_matches['Compound ID'].map(key)).groupby('query_key').Tc.max()
    rows=[dict(Compound_ID=r['ID'],All=all_best.get(key(r['ID']),np.nan),Viral=best.get(key(r['ID']),np.nan)) for r in lit]
    df=pd.DataFrame(rows); df.to_csv(result_file(out, '03 - coverage and scores', 'coverage_compound_best_matches.csv'),index=False)
    thresholds=np.linspace(TC_THRESHOLD,1,7); n=len(df)
    fig,axs=plt.subplots(1,2,figsize=(15,5))
    for col,label,color in [('All','All patents in file','#9ecae1'),('Viral','Viral patents only','#3182bd')]:
        counts=np.array([(df[col]>=t-1e-10).sum() for t in thresholds]); rate=counts/n
        z=1.96; center=(rate+z*z/(2*n))/(1+z*z/n); half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
        axs[0].plot(thresholds,100*rate,'o-',label=label,color=color); axs[0].fill_between(thresholds,100*(center-half),100*(center+half),color=color,alpha=.12)
        if col=='Viral':
            for i in (0,2,4): axs[0].annotate(f'{counts[i]}/{n}',(thresholds[i],100*rate[i]),xytext=(5,8),textcoords='offset points')
    axs[0].set(xlabel='Tc threshold',ylabel=f'% of {n} query compounds with a match',ylim=(0,100),title='A  Coverage by SureChEMBL matches'); axs[0].legend()
    v=df.Viral; counts=[int(v.isna().sum())]+[int(((v>=lo)&(v<hi)).sum()) for lo,hi in zip([.7,.8,.9],[.8,.9,1.000001])]
    bars=axs[1].bar(['No hit ≥ 0.70','0.70–0.80','0.80–0.90','0.90–1.00'],
                    counts,color=['#bdbdbd','#6baed6','#3182bd','#08519c'])
    axs[1].bar_label(bars)
    axs[1].set(xlabel='Best Tc per compound',ylabel='Number of query compounds',title='B  Best viral patent-associated match'); savefig(fig,result_file(out, '05 - figures', '030 - plot coverage compound by schembl matches'))


TITLE_KEYWORDS_GENERAL= [
    "viral", "virus", "virion", "virucid", "viremia", "viraemia", "virostatic",
    "oncolytic", "bacteriophage", "phage", "capsid", "nucleocapsid", "envelope", 
    "glycoprotein", "spike protein", "reverse transcriptase", "polymerase",
    "attenuated", "inactivated", "recombinant", "pseudotyped", "vector"
]
TITLE_KEYWORDS_DISEASES_FAMILIES = [
    "hepatitis", "immunodeficiency", "influenza", "herpes", "zoster", "varicella",
    "coronavirus", "covid", "sars", "dengue", "zika", "ebola", "chikungunya",
    "yellow fever", "measles", "rabies", "polio", "smallpox", "monkeypox", "mpox",
    "papilloma", "cytomegalo", "rhino", "enterovir", "picornavir", "filovir",
    "arenavir", "bunyavir", "paramyxo", "orthomyxo", "poxvir", "adenovir", "adenovirus", "norovir", "norovirus", "rotavir", "rotavirus", 
    "west nile", "marburg", "lassa", "hantavir", "polyomavir", "parvovir", 
    "retrovir", "lentivir", "flavivir", "togavir", "calicivir", "astrovir",
    "hepevir", "hepadnavir", "poxviridae", "retroviridae", "coronaviridae"
]
TITLE_KEYWORDS = TITLE_KEYWORDS_GENERAL + TITLE_KEYWORDS_DISEASES_FAMILIES
TITLE_WORDS = [
    "HIV", "HBV", "HCV", "HDV", "HEV", "HAV", "HSV", "CMV", "RSV", "EBV", "HPV",
    "VZV", "SARS", "CoV", "COVID", "MERS", "flu", "HTLV", "SIV", "WNV", "AAV"
]

# Explicit reconstructed title classification; original edge-generation script was not supplied.
VIRUS_PATTERNS = {
    'HIV / retrovirus': r'\bhiv\b|retrovir|lentivir|immunodeficiency|\bhtlv\b|\bsiv\b',
    'Generic antiviral (unspecified virus)': r'antiviral|anti-viral|virucid|\bvirus\b|\bviral\b',
    'Coronavirus': r'coronavirus|\bsars\b|covid|\bmers\b|\bcov\b',
    'HBV / other hepatitis': r'\bhbv\b|\bhdv\b|\bhev\b|\bhav\b|hepatitis(?![ -]*c\b)|hepadnavir',
    'Herpesviruses': r'herpes|zoster|varicella|cytomegalo|\b(hsv|cmv|ebv|vzv)\b',
    'Viral vector / gene therapy': r'vector|gene therapy|\baav\b',
    'HPV / pox / other DNA': r'papilloma|\bhpv\b|pox|mpox|adenovir|polyomavir|parvovir',
    'HCV': r'\bhcv\b|hepatitis[ -]*c\b',
    'Influenza': r'influenza|\bflu\b|orthomyxo',
    'RSV / respiratory': r'\brsv\b|respiratory syncytial|paramyxo|rhinovir',
    'Flavi / alphaviruses': r'dengue|zika|flavivir|chikungunya|alphavir|yellow fever|west nile|\bwnv\b|togavir',
    'Filovirus / other hemorrhagic': r'ebola|filovir|marburg|lassa|hantavir|arenavir|bunyavir|hemorrhagic',
}

def regenerate_legacy_inputs(lit, directory, destination, indexed_hits, threshold):
    """Rebuild the original plotting tables from the same thresholded hit cohort."""
    destination.mkdir(parents=True, exist_ok=True)
    by_id = {str(r['ID']): r['SMILES'] for r in lit}
    hits = indexed_hits[['Compound_ID', 'mol_id', 'Tc']].copy()
    hits['Compound ID'] = hits.Compound_ID.map(lambda value: normalize_compound(str(value)))
    hits['SMILES'] = hits.Compound_ID.astype(str).map(by_id)
    hits = hits.drop(columns='Compound_ID')
    hits.to_csv(destination/'legacy_index_hits.csv.gz',index=False,compression='gzip')
    con=bounded_duckdb()
    try:
        mapping=directory/'patent_compound_map.parquet'; patents=directory/'patents.parquet'
        def cols(path): return con.execute('DESCRIBE SELECT * FROM read_parquet(?)',[str(path)]).fetchdf()['column_name'].tolist()
        def pick(columns,names):
            return find_col(pd.DataFrame(columns=columns),names,True)
        mc,pc=cols(mapping),cols(patents)
        mcomp=pick(mc,['schembl_id','surechembl_id','compound_id','mol_id','id'])
        mpat=pick(mc,['patent_id','document_id','publication_id','patent'])
        pid=pick(pc,['patent_id','id','document_id','publication_id'])
        pnum=pick(pc,['patent_number','publication_number','patent_no','document_number'])
        title=pick(pc,['title','patent_title'])
        q=lambda x:'"'+x.replace('"','""')+'"'
        con.register('legacy_hits',hits)
        sql=f"""SELECT h.*, 'SCHEMBL' || CAST(h.mol_id AS VARCHAR) AS "SCHEMBL ID",
          CAST(p.{q(pnum)} AS VARCHAR) AS "Patent No", CAST(p.{q(title)} AS VARCHAR) AS "Patent Title"
          FROM legacy_hits h JOIN read_parquet(?) m ON h.mol_id=TRY_CAST(regexp_replace(CAST(m.{q(mcomp)} AS VARCHAR),'[^0-9]','','g') AS BIGINT)
          JOIN read_parquet(?) p ON CAST(m.{q(mpat)} AS VARCHAR)=CAST(p.{q(pid)} AS VARCHAR)"""
        all_matches=con.execute(sql,[str(mapping),str(patents)]).fetchdf().drop_duplicates()
    finally: con.close()
    all_matches=all_matches.dropna(subset=['Patent No'])
    all_matches.to_csv(destination/'legacy_all_patent_matches.csv.gz',index=False,compression='gzip')
    pattern='|'.join(re.escape(x) for x in TITLE_KEYWORDS)+r'|\b(?:'+'|'.join(re.escape(x) for x in TITLE_WORDS)+r')\b'
    viral=all_matches[all_matches['Patent Title'].fillna('').str.contains(pattern,case=False,regex=True)].copy()
    viral=viral.rename(columns={'Tc':'Tanimoto Similarity'})
    viral.to_csv(destination/'005 - surechembl search.csv.gz',index=False,compression='gzip')
    titles=viral[['Patent No','Patent Title']].drop_duplicates()
    associations=[]
    for group,regex in VIRUS_PATTERNS.items():
        matched=titles[titles['Patent Title'].fillna('').str.contains(regex,case=False,regex=True)]
        associations.extend((no,group) for no in matched['Patent No'])
    labels=pd.DataFrame(associations,columns=['Patent No','Virus group']).drop_duplicates()
    # Keep generic as a fallback only when no specific group was identified.
    generic='Generic antiviral (unspecified virus)'
    specific=set(labels.loc[labels['Virus group']!=generic,'Patent No'])
    labels=labels[~((labels['Virus group']==generic)&labels['Patent No'].isin(specific))]
    missing=set(viral['Patent No'])-set(labels['Patent No'])
    labels=pd.concat([labels,pd.DataFrame([(x,generic) for x in sorted(missing)],columns=labels.columns)],ignore_index=True)
    expanded=viral.merge(labels,on='Patent No',validate='many_to_many')
    edges=expanded.groupby(['Compound ID','Virus group'],as_index=False).agg(**{'Tc max':('Tanimoto Similarity','max'),'Patents':('Patent No','nunique')}).rename(columns={'Compound ID':'Compound'})
    groups=expanded.groupby('Virus group',as_index=False).agg(Patents=('Patent No','nunique'))
    groups['order']=groups['Virus group'].map({g:i for i,g in enumerate(VIRUS_PATTERNS)})
    groups=groups.sort_values('order').drop(columns='order')
    edges.to_csv(destination/'010 - edges.csv.gz',index=False,compression='gzip')
    groups.to_csv(destination/'020 - virus group nodes.csv.gz',index=False,compression='gzip')
    labels.to_csv(destination/'legacy_patent_title_classification.csv.gz',index=False,compression='gzip')
    (destination/'legacy_regeneration_report.json').write_text(json.dumps({'queries':len(lit),'threshold':threshold,'includes_fingerprint_identity':True,'indexed_hits':len(hits),'all_associations':len(all_matches),'viral_associations':len(viral),'edges':len(edges),'classification':'Reconstructed multi-label title rules; original classification script unavailable','patterns':VIRUS_PATTERNS},indent=2))


def export_coverage_figure(lit, scores, source, out, tc):
    viral = pd.read_csv(source/'005 - surechembl search.csv.gz', dtype={'Compound ID':str,'Patent No':str})
    edges = pd.read_csv(source/'010 - edges.csv.gz', dtype={'Compound':str})
    labels = pd.read_csv(source/'legacy_patent_title_classification.csv.gz',
                         dtype={'Patent No':str})
    group_map = {normalize_compound(str(r['ID'])):r['Group'] for r in lit}
    viral['Group'] = viral['Compound ID'].map(group_map)
    edges['Group'] = edges.Compound.map(group_map)
    if viral.Group.isna().any() or edges.Group.isna().any():
        raise ValueError('Unmapped compound IDs in the viral outputs')
    viral['Patent No'] = viral['Patent No'].astype(str)
    expanded = viral.merge(labels,on='Patent No',validate='many_to_many')
    category = expanded.groupby(['Virus group','Group'],as_index=False).agg(
        n_queries=('Compound ID','nunique'), n_publications=('Patent No','nunique'),
        n_analogues=('mol_id','nunique'))
    category.to_csv(result_file(out, '03 - coverage and scores', 'viral_patent_category_counts.csv'),index=False)
    best = edges.groupby('Compound')['Tc max'].max()
    inventory = scores[['Compound_ID','Group','Patent_MaxTc']].copy()
    query_keys = {str(r['ID']):r['InChIKey'] for r in lit}
    inventory['inchikey'] = inventory.Compound_ID.astype(str).map(query_keys)
    if inventory.inchikey.isna().any() or inventory.inchikey.duplicated().any():
        raise ValueError('Coverage inventory requires one InChIKey per query')
    inventory['viral_max_Tc'] = inventory.Compound_ID.map(normalize_compound).map(best)
    inventory.to_csv(result_file(out, '03 - coverage and scores', 'R45_indexed_viral_inventory.csv'),index=False)
    coverage = []
    for group in ('AIM','CM'):
        q = scores[scores.Group==group]
        v = viral[viral.Group==group]
        n_indexed = int(q.Patent_MaxTc.notna().sum())
        n_viral = v['Compound ID'].nunique()
        coverage.append(dict(Group=group,n_queries=len(q),n_indexed_queries=n_indexed,
            pct_indexed_queries=100*n_indexed/len(q),n_viral_queries=n_viral,
            pct_viral_queries=100*n_viral/len(q),n_viral_analogues=v.mol_id.nunique(),
            n_viral_publications=v['Patent No'].nunique()))
    coverage = pd.DataFrame(coverage).set_index('Group')
    coverage.to_csv(result_file(out, '03 - coverage and scores', 'AIM_CM_patent_coverage.csv'))
    fig,axes = plt.subplots(2,2,figsize=(12,9))
    coverage[['pct_indexed_queries','pct_viral_queries']].rename(columns={
        'pct_indexed_queries':'Indexed analogue','pct_viral_queries':'Viral patent link'
    }).plot.bar(ax=axes[0,0],rot=0,color=['#7b9fbb','#43746d'])
    axes[0,0].set(ylabel='Queries (%)',xlabel='',title='A  Patent coverage by group')
    axes[0,0].set_ylim(0,100)
    for group in ('AIM','CM'):
        best=scores.loc[scores.Group.eq(group),'Patent_MaxTc'].dropna()
        axes[0,1].hist(best,bins=np.linspace(tc,1,7),alpha=.55,label=group,color=COLORS[group])
    axes[0,1].set(xlabel='Maximum indexed Tanimoto similarity',ylabel='Queries with hits',
                  title='B  Best indexed match')
    axes[0,1].legend()
    for ax, metric, title in [
        (axes[1,0],'n_queries','C  Queries by viral category'),
        (axes[1,1],'n_publications','D  Publications by viral category'),
    ]:
        ax.set_title(title)
        if category.empty:
            ax.text(.5,.5,'No viral patent links',ha='center',transform=ax.transAxes)
            ax.set_axis_off()
            continue
        matrix=category.pivot(index='Virus group',columns='Group',values=metric)
        matrix=matrix.reindex(columns=['AIM','CM']).fillna(0).astype(int)
        sns.heatmap(matrix,annot=True,fmt='d',cmap='Blues',ax=ax,cbar=False)
        ax.set(xlabel='',ylabel='')
    savefig(fig,result_file(out, '05 - figures', 'Figure_8_patent_coverage'))
    print(coverage.to_string(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--literature',help='Optional labeled literature CSV')
    parser.add_argument('--surechembl-dir')
    parser.add_argument('--legacy-dir',help='Destination for the original plotting CSVs')
    parser.add_argument('--out',type=Path,default=result_root('6.1'))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--release',default='2026-10-06',help='Label for the local SureChEMBL release')
    args=parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    base=Path(__file__).resolve().parent
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    directory=base/args.surechembl_dir if args.surechembl_dir else base/'surechembl'
    if not args.surechembl_dir and not (directory/'fpsim2_fingerprints.h5').is_file():
        directory=base
    if args.literature:
        literature_path=base/args.literature
    else:
        from step0e_molecular_registry import load_registry
        ds,_,_,_=load_registry(base)
        q=ds.loc[ds.set.eq('Literature'),['smiles_std','name','method','inchikey']].rename(columns={'smiles_std':'SMILES','name':'Compound_ID','method':'Group','inchikey':'InChIKey'})
        literature_path=result_file(out, '01 - dataset', 'literature_step6_input.csv')
        q.to_csv(literature_path,index=False)
        q.to_csv(result_file(out, '01 - dataset', 'literature_labels_resolved.csv'),index=False)
        (result_file(out, '01 - dataset', 'literature_label_alignment.txt')).write_text('Alignment: saved Step 1 registry\n',encoding='utf-8')
    lit, _=read_set(literature_path,'Literature',curated=not bool(args.literature))
    if set(r['Group'] for r in lit) != {'CM', 'AIM'}:
        raise ValueError('Expected both AIM and CM literature compounds')
    global BASE, OUTPUT_DIR, TC_THRESHOLD, MIN_TC, LEGACY_DIR
    TC_THRESHOLD=MIN_TC=0.70
    LEGACY_DIR=base/args.legacy_dir if args.legacy_dir else out/'04 - intermediate patent data'
    BASE=LEGACY_DIR.parent
    OUTPUT_DIR=out/'05 - figures'
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    scores=surechembl_patent_analysis(lit,directory,out,TC_THRESHOLD,args.workers)
    hits=pd.read_csv(result_file(out, '02 - indexed matches', 'surechembl_all_hits_Tc_ge_070.csv.gz'),dtype={'Compound_ID':str,'mol_id':'int64'})
    regenerate_legacy_inputs(lit,directory,LEGACY_DIR,hits,TC_THRESHOLD)
    export_coverage_figure(lit,scores,LEGACY_DIR,out,TC_THRESHOLD)
    if not pd.read_csv(LEGACY_DIR/'010 - edges.csv.gz').empty:
        generate_original_figures()
    original_coverage(lit,directory,out)
    (result_file(out, '06 - execution', 'step6_coverage_manifest.json')).write_text(json.dumps({
        'seed':SEED,'release_label':args.release,'threshold':TC_THRESHOLD,'indexed_fingerprint_identity_included':True,
        'reference_directory':str(directory.resolve()),
        'query_count':len(lit),'viral_context':'multilabel patent-title keyword classification',
        'coverage_denominator':'all literature queries in each group',
        'category_counts':'unique queries, indexed analogues and patent publication numbers within each category and group'
    },indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
