#!/usr/bin/env python3
"""Step 7: DCNS ranking, component ablation and patent-coverage case study.

Run after Steps 1, 5.0 and 6.2. Requires numpy, pandas, rdkit,
matplotlib and Pillow. English outputs only.
Defaults use the shared Step 1 registry, Step 5.0 parameters and the indexed
Step 6.2 Eq. (4) table. --step62 may also point to Step 6.2g results.
Explicit --data/--patent/--scores paths support extracted result files.
Outputs: results - step7, organized by analysis, plus execution metadata.
The published cohort check (123 queries: 47 AIM, 76 CM) is retained.
"""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, Draw
from rdkit.Chem.Scaffolds import MurckoScaffold
from step0d_result_layout import result_file, result_root
from step0c_pipeline_config import DEFAULT_SEED, write_seed_manifest
from step0e_molecular_registry import load_registry
from step0h_output_sequence import output_file
from step0m_progress import Progress

ROOT = Path(__file__).resolve().parent


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def input_file(path, optional=False):
    path = Path(path).resolve()
    if not path.is_file():
        if optional:
            print('[Optional cross-check unavailable]', path, flush=True)
            return None
        raise FileNotFoundError(f'Missing input: {path}. Run the upstream step or supply an explicit path.')
    print('[INPUT]', path, flush=True)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for opt in ('data', 'patent', 'scores'):
        ap.add_argument('--' + opt, type=Path)
    ap.add_argument('--data-dir', type=Path, default=ROOT,
                    help='Project containing the audited Step 1 registry')
    ap.add_argument('--step5', type=Path, default=result_root('5.0'))
    ap.add_argument('--step62', type=Path, default=result_root('6.2'),
                    help='Step 6.2 or Step 6.2g results directory')
    ap.add_argument('--out', type=Path, default=result_root('7'))
    ap.add_argument('--seed', type=int, help='Must agree with the Step 5.0 manifest when available')
    ap.add_argument('--k', type=int, help='Defaults to the Step 5.0 manifest, otherwise 10')
    ap.add_argument('--calibration-n', type=int,
                    help='Defaults to the Step 5.0 manifest, otherwise 800')
    args = ap.parse_args(argv)
    progress = Progress('Step 7', 5)
    progress.start('Loading upstream inputs and calibration parameters')
    step5 = args.step5.resolve()
    step62 = args.step62.resolve()
    manifest_path = step5 / '10 - execution' / 'run_manifest.json'
    upstream = None
    if manifest_path.is_file():
        upstream = json.loads(manifest_path.read_text(encoding='utf-8'))
        parameters = upstream['parameters']
    else:
        parameters = {}
        print('[WARNING] Step 5.0 manifest unavailable; using explicit parameters or published defaults.', flush=True)
    for name, default in [('seed', DEFAULT_SEED), ('k', 10), ('calibration_n', 800)]:
        requested = getattr(args, name)
        saved = parameters.get(name)
        if saved is not None and requested is not None:
            check(requested == int(saved), f'--{name.replace("_", "-")} differs from Step 5.0')
        setattr(args, name, int(saved) if saved is not None else (default if requested is None else requested))
    check(args.k >= 1 and args.calibration_n >= 50, 'k >= 1 and calibration-n >= 50 required')
    check(args.k == 10, 'This case study requires k=10: the Step 6.2 conventional comparison is exported at k=10 only.')
    check(0 <= args.seed < 2**32, 'Seed must be in [0, 2**32)')

    data = input_file(args.data or result_root('1', args.data_dir) / '01 - dataset' / 'ro5_physicochemical_descriptors.csv')
    patent_dir = step62 / '03 - DCNS vs P-DCNS'
    pat = input_file(args.patent or output_file(patent_dir, 'DCNS_vs_PDCNS_Eq4.csv.gz'))
    scores = input_file(args.scores or step5 / '08 - novelty extensions' / '02_all_literature_scores_long.csv',
                        optional=args.scores is None)
    if args.data:
        ds = pd.read_csv(data, dtype=str, keep_default_na=False)
    else:
        ds, _, _, _ = load_registry(args.data_dir)
    required = {'set', 'name', 'method', 'inchikey', 'smiles_std'}
    check(required.issubset(ds.columns), 'Missing Step 1 columns: ' + str(required - set(ds.columns)))
    ds['set']=ds['set'].str.lower()
    q=ds[ds.set=='literature'].copy().reset_index(drop=True)
    r=ds[ds.set.isin(['approved','chembl','drugcentral'])].drop_duplicates('inchikey').reset_index(drop=True)
    p=pd.read_csv(pat,dtype={'id':str})
    p=p[(p.fingerprint=='ECFP4')&(p.k==args.k)&(p.formula=='Original')].copy()
    check(len(p)==len(q)==123 and q.inchikey.is_unique and q.name.is_unique and p.inchikey.is_unique and set(q.inchikey)==set(p.inchikey),'Query keys differ')
    p=p.set_index('inchikey').loc[q.inchikey].reset_index()
    check((q.name==p.id).all() and (q.method==p.group).all() and q.method.value_counts().to_dict()=={'AIM':47,'CM':76},'ID or group mismatch')
    check(p.exact_InChIKey_in_patents.isin([True,False]).all() and p.S_NN.between(0,1).all(),'Incomplete patent data')
    progress.start('Recomputing ECFP4 components and checking upstream scores')
    check(len(r) > args.k, 'Reference must have more than k unique keys')
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    def describe(df):
        mols=[Chem.MolFromSmiles(s) for s in df.smiles_std]
        check(all(mols),'Invalid structure')
        df['scaffold']=[Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) for m in mols]
        return [gen.GetFingerprint(m) for m in mols]
    qf,rf=describe(q),describe(r)
    keys=r.inchikey.to_numpy()
    def sim(fp,key):
        a=np.array(DataStructs.BulkTanimotoSimilarity(fp,rf))
        a[keys==key]=-1
        return a
    def local(a): return np.partition(a,-args.k)[-args.k:].mean()
    anchors=np.random.default_rng(args.seed).choice(len(r),min(args.calibration_n,len(r)),replace=False)
    base=max(1e-6,float(np.median([local(sim(rf[i],keys[i])) for i in anchors])))
    neighbors=[]
    for i,row in q.iterrows():
        a=sim(qf[i],row.inchikey)
        idx=np.argsort(-a,kind='stable')[:args.k]
        q.loc[i,'D_NN']=1-a.max()
        q.loc[i,'Slocal']=local(a)
        q.loc[i,'D_local']=np.clip(1-local(a)/base,0,1)
        q.loc[i,'D_scaf']=int(bool(row.scaffold) and not ((r.scaffold==row.scaffold)&(keys!=row.inchikey)).any())
        for rank,j in enumerate(idx,1):
            neighbors.append(dict(id=row['name'],rank=rank,Tc=a[j],source=r.at[j,'set'],ref_id=r.at[j,'name'],
              ref_key=keys[j],ref_smiles=r.at[j,'smiles_std'],ref_scaffold=r.at[j,'scaffold']))
    nn=pd.DataFrame(neighbors)
    q['Two']=(q.D_NN+q.D_scaf)/2
    q['DCNS']=(q.D_NN+q.D_local+q.D_scaf)/3
    err=abs(q.DCNS-p.score_conventional)
    print('Reference size, baseline, maximum DCNS deviation:',len(r),base,err.max(),flush=True)
    check(np.allclose(q.DCNS,p.score_conventional,atol=1e-9,rtol=0),'Step 6.2 conventional DCNS mismatch. Check dataset, order and seed.')
    if scores:
        s=pd.read_csv(scores)
        s=s[s.fingerprint=='ECFP4'].pivot(index='inchikey',columns='formula',values='score').loc[q.inchikey]
        for col in ['D_NN','D_local','D_scaf','Original']:
            check(np.allclose(s[col],q['DCNS' if col=='Original' else col],rtol=0,atol=1e-9),'Step 5 discrepancy: '+col)
    q['exact_key']=p.exact_InChIKey_in_patents
    q['nonidentical_Tc']=p.S_NN
    q['analogue70']=p.S_NN.ge(.70)
    q['any70']=q.exact_key|q.analogue70
    q['analogue_only']=q.analogue70&~q.exact_key
    progress.start('Exporting rankings, selection changes and pair comparisons')
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    result_file(out, '99 - execution metadata', 'run_manifest.json').write_text(
        json.dumps({'step': '7', 'status': 'running'}), encoding='utf-8')
    def destination(name):
        suffix = Path(name).suffix.lower()
        if suffix in ('.png', '.pdf'):
            category = '04 - figures'
        elif name == 'README.txt':
            category = '05 - documentation'
        elif name.startswith('05_'):
            category = '02 - molecular neighbors'
        elif name.startswith(('06_', '13_', '14_')):
            category = '03 - pair comparisons'
        else:
            category = '01 - rankings and selection'
        return result_file(out, category, name)

    def save(x,name): x.to_csv(destination(name+'.csv'),index=False,encoding='utf-8-sig')
    methods=['D_NN','Two','DCNS']
    # Cutoffs are applied to the same pooled ranking. Keep 10% last for the original case study.
    thresholds=[5,10,15,20,25,30,50]
    stats,overlap,allrows=[],[],[]
    for pct in [v for v in thresholds if v!=10]+[10]:
        n=(pct*len(q)+99)//100
        sets={}
    
        for m in methods:
            rank=q[m].rank(ascending=False,method='first').astype(int)
            q['rank_'+m]=rank
            q['top_'+m]=rank<=n
            t=q[rank<=n]
            sets[m]=set(t.index)
            count=t.scaffold.replace('',np.nan).nunique()
            stats.append(dict(percent=pct,method=m,n=n,AIM=(t.method=='AIM').sum(),CM=(t.method=='CM').sum(),
                unique_scaffolds=count,Sd=count/n,acyclic=(t.scaffold=='').sum(),
                mean_pairwise_Tc=np.mean([DataStructs.TanimotoSimilarity(qf[i],qf[j]) for i,j in combinations(t.index,2)]),
                cutoff=t[m].min(),tied_outside=((rank>n)&q[m].eq(t[m].min())).sum(),
                **{c:int(t[c].sum()) for c in ['exact_key','analogue70','analogue_only','any70']}))
        for a,b in combinations(methods,2):
            x,y=sets[a],sets[b]
            def ids(indices): return '|'.join(q.loc[sorted(indices),'name'])
            overlap.append(dict(percent=pct,n=n,A=a,B=b,shared=len(x&y),Jaccard=len(x&y)/len(x|y),A_only=ids(x-y),B_only=ids(y-x)))
        q['gain_vs_Two']=q.rank_Two-q.rank_DCNS
        q['DCNS_only']=q.top_DCNS&~(q.top_D_NN|q.top_Two)
        q['change_vs_Two']=np.select([q.top_DCNS&~q.top_Two,q.top_Two&~q.top_DCNS],['entered','left'],'unchanged')
        q['percent']=pct
        q['n_selected']=n
        allrows.append(q.copy())

    summary=pd.DataFrame(stats).sort_values('percent',kind='stable')
    comp=pd.DataFrame(overlap).sort_values('percent',kind='stable')
    table=pd.concat(allrows,ignore_index=True).sort_values(['percent','rank_DCNS'])
    save(summary,'01_summary')
    save(table,'03_rankings')
    save(table[table.top_DCNS|table.top_Two|table.top_D_NN],'04_selection_union')
    save(nn,'05_neighbors')
    print(comp.to_string(index=False))
    print('Cutoff ties:',summary.loc[summary.tied_outside>0,['percent','method','tied_outside']])
    pairs=[]
    all_pairs=[]
    for i,j in combinations(q.index,2):
        a,b=q.loc[i],q.loc[j]
        all_pairs.append(dict(ID_A=a['name'],ID_B=b['name'],group_A=a.method,group_B=b.method,
            SMILES_A=a.smiles_std,SMILES_B=b.smiles_std,scaffold_A=a.scaffold,scaffold_B=b.scaffold,
            Tc=DataStructs.TanimotoSimilarity(qf[i],qf[j]),delta_NN=a.D_NN-b.D_NN,
            delta_local=a.D_local-b.D_local,delta_scaf=a.D_scaf-b.D_scaf,delta_DCNS=a.DCNS-b.DCNS,
            matched=a.D_scaf==b.D_scaf and abs(a.D_NN-b.D_NN)<=.01+1e-12,
            reversal=abs(a.Two-b.Two)>1e-12 and abs(a.DCNS-b.DCNS)>1e-12 and (a.Two-b.Two)*(a.DCNS-b.DCNS)<0))
        if a.D_scaf!=b.D_scaf or abs(a.D_NN-b.D_NN)>.01+1e-12: continue
        if a.DCNS<b.DCNS: a,b=b,a
        pairs.append(dict(A=a['name'],B=b['name'],D_scaf=a.D_scaf,delta_NN=a.D_NN-b.D_NN,
            delta_local=a.D_local-b.D_local,delta_DCNS=a.DCNS-b.DCNS,
            reversal=a.D_NN<b.D_NN-1e-12 and a.DCNS>b.DCNS+1e-12,
            cutoff_swap=a.change_vs_Two=='entered' and b.change_vs_Two=='left',
            abs_local=abs(a.D_local-b.D_local)))
    save(pd.DataFrame(all_pairs),'06_all_7503_pairs')
    pair_columns=['A','B','D_scaf','delta_NN','delta_local','delta_DCNS','reversal','cutoff_swap','abs_local']
    pairs=pd.DataFrame(pairs,columns=pair_columns).astype({'reversal':bool,'cutoff_swap':bool}).sort_values(['cutoff_swap','reversal','abs_local'],ascending=False,kind='stable')
    used=set()
    chosen=[]
    for ix,v in pairs.iterrows():
        if v.reversal and not used.intersection([v.A,v.B]):
            chosen.append(ix)
            used.update([v.A,v.B])
            if len(chosen)==4: break
    pairs['figure_pair']=[chosen.index(ix)+1 if ix in chosen else 0 for ix in pairs.index]
    save(pairs,'06_matched_pairs')
    save(pairs[pairs.reversal],'06_rank_reversals')
    save(table[table.change_vs_Two!='unchanged'],'04_entered_removed')
    comp['replaced']=comp.n-comp.shared
    comp['replaced_percent']=100*comp.replaced/comp.n
    save(comp,'02_overlap')
    print(len(pairs),pairs.reversal.sum(),pairs.loc[chosen].to_string(index=False))
    note=f"""Step 7 | ECFP4 (2048 bits), RDKit {rdBase.rdkitVersion}
    Inputs: {data.name}, {pat.name}. Optional Step 5 cross-check: {bool(scores)}.
    Combined reference: {len(r)} unique keys. Same keys excluded per query.
    Median top-{args.k} similarity of {len(anchors)} anchors (seed {args.seed}): {base:.12f}.
    Maximum absolute deviation from conventional DCNS in Step 6.2: {err.max():.3g}.
    Top {thresholds}% of {len(q)} pooled queries, rounded up. Figure 08 and cutoff_swap use 10% only. Stable ties by Step 1 row order.
    Two = (D_NN + D_scaf)/2. DCNS = (D_NN + D_scaf + D_local)/3.
    Positive gain indicates a better rank with DCNS. Sd = distinct nonempty scaffolds / n.
    Patent counts are queries, not publications. Full Step 6.2 scan only.
    exact_key: identical standardized InChIKey. analogue70: at least one other key with Tc >= 0.70.
    any70: union. analogue_only: analogue70 without exact_key. No patent information enters ranking.\nCalibration k={args.k}; requested anchors={args.calibration_n}; seed={args.seed}.
    Pairs: same scaffold absence indicator (not necessarily same scaffold), absolute D_NN gap <= 0.01.
    A has higher or equal DCNS. Deltas are A minus B. Strict reversals exclude ties (tolerance 1e-12).
    {int(pairs.reversal.sum())} strict reversals among {len(pairs)} eligible pairs. Pairs share molecules.
    Figure: up to four disjoint reversals, prioritizing direct cutoff swaps, then largest absolute local gap.
    Selected examples are illustrative. No biological activity or legal novelty is inferred.
    """
    destination('README.txt').write_text(note,encoding='utf-8')
    progress.start('Rendering molecular examples and comparison figures')

    def score_lines(v):
        components=rf'$D_{{NN}}$ {v.D_NN:.4f}    $D_{{local}}$ {v.D_local:.4f}    $D_{{scaf}}$ {v.D_scaf:.0f}'
        return components, f'DCNS  {v.DCNS:.4f}     |     Rank  {v.rank_Two} → {v.rank_DCNS}'

    def draw(rows,filename):
        if not len(rows):
            fig,ax=plt.subplots(figsize=(8,2))
            ax.axis('off')
            ax.text(.5,.5,'No eligible examples for this comparison.',ha='center',va='center')
            for ext in ['png','pdf']: fig.savefig(destination(filename+'.'+ext),dpi=300,bbox_inches='tight')
            plt.close(fig)
            return
        fig,axes=plt.subplots(len(rows),4,figsize=(14,3.8*len(rows)),squeeze=False)
        for k,v in enumerate(rows.itertuples()):
            for side,ident in enumerate([v.A,v.B]):
                a=q[q.name==ident].iloc[0]
                ref=nn[nn.id==ident].iloc[0]
                color=['#111111','#111111'][side]
                for col,(sm,sc) in enumerate([(a.smiles_std,a.scaffold),(ref.ref_smiles,ref.ref_scaffold)]):
                    ax=axes[k,2*side+col]
                    mol=Chem.MolFromSmiles(sm)
                    atoms=mol.GetSubstructMatch(Chem.MolFromSmiles(sc)) if sc else ()
                    ax.imshow(Draw.MolToImage(mol,size=(1100,760),highlightAtoms=list(atoms),highlightColor=(.78,.88,.98)))
                    ax.axis('off')
                    if not col:
                        title=f"{k+1}{'AB'[side]}   |   {a.method}{ident}"
                        label,final=score_lines(a)
                        ax.text(.5,-.17,final,ha='center',va='top',color=color,weight='bold',transform=ax.transAxes,fontsize=10)
                    else:
                        title=f"Nearest neighbor   |   Tc {ref.Tc:.3f}"
                        label=f"{ref.source}   {str(ref.ref_id)[:29]}\nQuery mean Tc (k = {args.k})   {a.Slocal:.3f}"
                    ax.set_title(title,color=color,fontsize=11,fontweight='bold')
                    ax.text(.5,-.05,label,ha='center',va='top',transform=ax.transAxes,fontsize=9)
        fig.subplots_adjust(left=.015,right=.985,top=.975,bottom=.045,wspace=.10,hspace=.55)
        fig.text(.5,-.05,f'Rank: (DNN + Dscaf) / 2 → DCNS ({len(q)} compounds)',ha='center',fontsize=10)
        for ext in ['png','pdf']: fig.savefig(destination(filename+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)

    draw(pairs.loc[chosen],'07_rank_reversals')
    entered=q.loc[q.change_vs_Two=='entered','name'].tolist()
    left=q.loc[q.change_vs_Two=='left','name'].tolist()
    draw(pd.DataFrame(dict(A=entered,B=left)),'08_cutoff_changes')

    ink='#161616'
    teal='#205987'
    rust='#AE481B'
    # Figures 10-13. Export both publication and screen versions.
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','text.color':ink})
    def export(fig,stem):
        for extension in ['pdf','png']:
            fig.savefig(destination(stem+'.'+extension),dpi=300,bbox_inches='tight',pad_inches=.12)
        plt.close(fig)

    # 10. Separate lists within each threshold, not matched molecular pairs.
    from matplotlib.patches import Rectangle
    from rdkit.Chem import rdDepictor
    groups=[]
    for pct in thresholds:
        t=table[table.percent==pct]
        ent=t[t.change_vs_Two=='entered'].sort_values('rank_DCNS')
        gone=t[t.change_vs_Two=='left'].sort_values('rank_DCNS')
        check(len(ent)==len(gone),'Unequal selection sizes')
        rows=(len(ent)+1)//2
        groups.append((pct,int(t.n_selected.iloc[0]),ent,gone,rows))
    height=1.35+sum(.53+max(.45,2.77*g[-1]) for g in groups)
    width=14
    fig=plt.figure(figsize=(width,height))
    def label(x,y,txt,size=11,c=ink,bold=False,align='center'):
        fig.text(x/width,1-y/height,txt,fontsize=size,color=c,weight='bold' if bold else 'normal',ha=align,va='center')
    label(3.5,1.08,'Entered the DCNS selection',13,ink,False)
    label(10.5,1.08,'Left the selection',13,ink,False)
    y=1.35
    for k,(pct,n,ent,gone,rows) in enumerate(groups):
        fig.add_artist(Rectangle((0,1-(y+.42)/height),1,.42/height,transform=fig.transFigure,facecolor='white'))
        label(.12,y+.21,f"{'ABCDEFG'[k]}     Top {pct}%     ·     n = {n}",13,ink,True,'left')
        label(13.86,y+.21,f'{len(ent)} of {n} replaced',11,ink,False,'right')
        y+=.53
        if not rows:
            label(7,y+.15,'The two-component score and DCNS selected the same compounds.')
        for side,(subset,col) in enumerate([(ent,ink),(gone,ink)]):
            for j,(_,v) in enumerate(subset.iterrows()):
                x=7*side+(3.5 if j==len(subset)-1 and j%2==0 else 1.75+3.5*(j%2))
                top=y+2.77*(j//2)
                label(x,top+.13,f"{v.method}{v['name']}",11,col,True)
                mol=Chem.MolFromSmiles(v.smiles_std)
                rdDepictor.Compute2DCoords(mol)
                atoms=mol.GetSubstructMatch(Chem.MolFromSmiles(v.scaffold)) if v.scaffold else ()
                if v.scaffold and not atoms:
                    atoms=mol.GetSubstructMatch(MurckoScaffold.GetScaffoldForMol(mol))
                check(not v.scaffold or atoms,'Scaffold mapping failed for '+v['name'])
                ax=fig.add_axes([(x-1.68)/width,1-(top+2.08)/height,3.36/width,1.79/height])
                ax.imshow(Draw.MolToImage(mol,size=(990,528),highlightAtoms=list(atoms),highlightColor=(.73,.86,.98)))
                ax.axis('off')
                components,final=score_lines(v)
                label(x,top+2.21,components,10)
                label(x,top+2.46,final,10,col,True)
        y+=max(.45,2.77*rows)
    export(fig,'10_structural_changes')

    # 11 and 12. Show actual values even where methods coincide.
    def matrix_panels(stem,metrics,footer):
        fig,axs=plt.subplots(len(metrics),1,figsize=(11,2.25*len(metrics)+.75))
        fig.subplots_adjust(left=.18,right=.98,top=.9,bottom=.15,hspace=.78)
        for ax,(key,title,fmt) in zip(axs,metrics):
            a=summary.pivot(index='method',columns='percent',values=key).loc[methods,thresholds].to_numpy()
            if fmt=='pct':
                a=100*a/np.array([g[1] for g in groups])
            ax.imshow(a,aspect='auto',cmap='viridis',vmin=0 if fmt in ['pct','d'] else a.min()-.002,vmax=a.max()*1.001)
            ax.set_xticks(range(7),[f'{g[0]}%\n(n={g[1]})' for g in groups])
            ax.set_yticks(range(3),['DNN','Two-component','DCNS'])
            ax.set_title(title,loc='left',fontweight='bold',pad=8)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=6)
            for (i,j),v in np.ndenumerate(a):
                val=f'{v:.1f}%' if fmt=='pct' else format(v,fmt)
                ax.text(j,i,val,ha='center',va='center',color='white' if ax.images[0].norm(v)<.5 else ink,fontsize=11)
        fig.text(.025,.018,footer,fontsize=10)
        export(fig,stem)
    matrix_panels('11_structural_diversity',[
     ('unique_scaffolds','A   Distinct Bemis–Murcko scaffolds','d'),
     ('Sd','B   Distinct scaffolds per selected molecule','.3f'),
     ('mean_pairwise_Tc','C   Mean pairwise ECFP4 Tanimoto similarity','.4f')],
     'Lighter shading denotes larger values within each panel. Two-component score = (DNN + Dscaf) / 2.')
    matrix_panels('12_patent_coverage',[
     ('exact_key','A   Exact standardized InChIKey match','d'),
     ('analogue_only','B   Analogue at Tc ≥ 0.70 without an exact match','d'),
     ('any70','C   Any match (A + B), as a percentage of the selection','pct')],
     'Panels A and B count selected molecules, not patent documents. Coverage refers to the SureChEMBL collection used in Step 6.2.')

    # 13. Orient pairs by the baseline score to avoid conditioning on the outcome.
    u=pd.DataFrame(all_pairs)
    u=u[u.matched].copy()
    direction=np.where(u.delta_NN>1e-12,-1,1)
    u['local_shift']=direction*u.delta_local
    u['score_shift']=direction*u.delta_DCNS
    u['NN_gap']=abs(u.delta_NN)
    u['tie']=u.NN_gap.le(1e-12)|u.score_shift.abs().le(1e-12)
    check(np.allclose(3*u.score_shift,u.local_shift-u.NN_gap,atol=2e-12),'Pair identity failed')
    save(u,'13_pair_plot_data')
    fig,axs=plt.subplots(1,2,figsize=(12,5.25))
    fig.subplots_adjust(left=.09,right=.98,top=.84,bottom=.24,wspace=.32)
    for i,ax in enumerate(axs):
        ax.axhline(0,color='#9DAEBB',lw=.8)
        ax.axvline(0,color='#9DAEBB',lw=.8)
        if i:
            ax.plot([0,.01],[0,.01],ls='--',lw=1,color=ink)
        for mask,c,marker,title in [(~u.reversal&~u.tie,'#426C96','o','Order retained'),(u.tie,'#78619C','x','Tie'),(u.reversal,rust,'^','Order reversed')]:
            v=u[mask]
            ax.scatter(v.NN_gap if i else v.local_shift,v.local_shift if i else v.score_shift,
                       s=22,c=c,alpha=.72,marker=marker,label=f'{title} ({len(v)})')
        ax.set_xlabel('DNN gap' if i else 'ΔDlocal')
        ax.set_ylabel('ΔDlocal' if i else 'ΔDCNS')
        ax.set_title(['A   Local and total score differences','B   Local shift relative to the DNN gap'][i],loc='left',weight='bold',pad=12)
        ax.spines[['top','right']].set_visible(False)
    axs[1].set_xlim(-.00035,.01035)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.052),frameon=False)
    fig.text(.03,.018,'Differences are lower minus higher DNN (input order for ties). Dashed line: ΔDlocal = DNN gap. Pairs can share molecules.',fontsize=10)
    export(fig,'13_local_score_shifts')
    with destination('README.txt').open('a',encoding='utf-8') as f:
        f.write('Figure 10 compares sets, not individually matched compounds. Figures 11 and 12 use panel-specific shading.\nFigure 13 uses equal scaffold status and absolute DNN gap <= 0.01. For unequal DNN, 3 x score shift = local shift minus DNN gap. This identity is descriptive, not independent validation.\n')

    # 14. Exploratory analysis of similarity between the two query molecules.
    counts=[]
    for threshold in [i/10 for i in range(11)]:
        sub=u[u.Tc>=threshold]
        nr=int(sub.reversal.sum())
        nt=int(sub.tie.sum())
        counts.append(dict(min_pair_Tc=threshold,eligible=len(sub),reversed=nr,ties=nt,
           retained=len(sub)-nr-nt,percent_of_all=100*nr/len(sub) if len(sub) else np.nan))
    save(pd.DataFrame(counts),'14_pair_thresholds')
    rev=u[u.reversal].sort_values('Tc',ascending=False).copy()
    ranking=q.set_index('name')
    def cutoffs(row):
        a,b=ranking.loc[row.ID_A],ranking.loc[row.ID_B]
        return ','.join(str(p) for p in thresholds if
            min(a.rank_Two,b.rank_Two)<=(len(q)*p+99)//100<max(a.rank_Two,b.rank_Two)
            and min(a.rank_DCNS,b.rank_DCNS)<=(len(q)*p+99)//100<max(a.rank_DCNS,b.rank_DCNS))
    rev['opposite_membership_changes_pct']=rev.apply(cutoffs,axis=1) if len(rev) else pd.Series(index=rev.index,dtype=str)
    save(rev,'14_reversals_by_similarity')
    cases=pd.concat([rev.head(1),rev[rev.opposite_membership_changes_pct!=''].head(1)]).drop_duplicates()
    print(cases[['ID_A','ID_B','Tc','opposite_membership_changes_pct']])
    # Generate depictions from each selected molecule; no study-specific alignment core.
    profiles=[]
    # Additional exports for direct inspection of all 123 compounds.
    matrix=np.asarray([DataStructs.BulkTanimotoSimilarity(f, qf) for f in qf])
    check(np.allclose(matrix,matrix.T) and np.allclose(np.diag(matrix),1),'Invalid Tc matrix')
    pd.DataFrame(matrix,index=q['name'],columns=q['name']).to_csv(destination('00_Tanimoto_matrix.csv'),index_label='ID')
    save(q[['name','method','inchikey','smiles_std','scaffold','D_NN','D_local','D_scaf','Two','DCNS','rank_D_NN','rank_Two','rank_DCNS']].sort_values('rank_DCNS'),'00_full_ranking')
    # Journal figures. Score and selection calculations above remain unchanged.
    from rdkit.Chem.Draw import rdMolDraw2D
    from PIL import Image
    import io
    plt.rcdefaults()
    plt.rcParams.update({'font.size':9,'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':.7,'pdf.fonttype':42,'lines.linewidth':1.2})
    blue,red='#205987','#AE481B'
    def output(f,name):
        for ext in ('pdf','png'):
            f.savefig(destination(name+'.'+ext),dpi=500,bbox_inches='tight',pad_inches=.05)
        plt.close(f)
    profile_rows=max(1,len(cases))
    fig,axs=plt.subplots(profile_rows,3,figsize=(10.5,2.8*profile_rows),squeeze=False,gridspec_kw={'width_ratios':[1.1,1.1,1]})
    if not len(cases):
        for ax in axs.flat: ax.axis('off')
        axs[0,1].text(.5,.5,'No strict rank reversals found.',ha='center',va='center')
    fig.subplots_adjust(hspace=.43,wspace=.27,top=.90,bottom=.13)
    for i,(_,case) in enumerate(cases.iterrows()):
        ax=axs[i,2]
        for j,key in enumerate([case.ID_A,case.ID_B]):
            v=ranking.loc[key]
            tag=v.method+str(key)
            cell=axs[i,j]
            cell.axis('off')
            mol=Chem.MolFromSmiles(v.smiles_std)
            rdDepictor.Compute2DCoords(mol)
            conf=mol.GetConformer()
            for idx in range(mol.GetNumAtoms()):
                pos=conf.GetAtomPosition(idx)
                conf.SetAtomPosition(idx,(pos.y,-pos.x,0.))
            drawer=rdMolDraw2D.MolDraw2DCairo(1320,770)
            opts=drawer.drawOptions()
            opts.useBWAtomPalette()
            opts.bondLineWidth=4.5
            opts.maxFontSize=62
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            cell.imshow(Image.open(io.BytesIO(drawer.GetDrawingText())))
            cell.set_title(tag,weight='bold',pad=2)
            cell.text(.5,-.05,score_lines(v)[0],transform=cell.transAxes,ha='center',fontsize=8.6)
            cell.text(.5,-.19,f'DCNS {v.DCNS:.4f}      Rank {v.rank_Two} → {v.rank_DCNS}',transform=cell.transAxes,ha='center',fontsize=9)
            ne=nn[nn.id==key].sort_values('rank')
            profiles.append(dict(panel='AB'[i],compound=tag,pair_Tc=case.Tc,D_NN=v.D_NN,D_local=v.D_local,D_scaf=v.D_scaf,DCNS=v.DCNS,rank_Two=v.rank_Two,rank_DCNS=v.rank_DCNS,mean_Tc=v.Slocal,**{f'Tc_{i}':val for i,val in enumerate(ne.Tc,1)}))
            ax.plot(ne['rank'],ne.Tc,['o-','s--'][j],color=['#1f77b4','#d62728'][j],ms=4,label=f'{tag} ({v.Slocal:.4f})')
        ax.set(xticks=range(1,args.k+1),xlabel='Neighbor rank',ylabel='Tanimoto coefficient')
        ax.legend(frameon=False,fontsize=8,loc='upper right')
        fig.text(.073,ax.get_position().y1+.042,'AB'[i],weight='bold',fontsize=12)
        fig.text(.106,ax.get_position().y1+.042,f'Pairwise Tc = {case.Tc:.3f}',fontsize=10)
    profile_columns=['panel','compound','pair_Tc','D_NN','D_local','D_scaf','DCNS','rank_Two','rank_DCNS','mean_Tc']+[f'Tc_{i}' for i in range(1,args.k+1)]
    save(pd.DataFrame(profiles,columns=profile_columns),'14_profile_values')
    output(fig,'14_pair_profiles')
    # S34: keep all seven panels and all IDs, plus the replacement curve.
    f,axes=plt.subplots(2,4,figsize=(13.6,6))
    f.subplots_adjust(wspace=.38,hspace=.95,top=.92,bottom=.15)
    for i,pct in enumerate(thresholds):
        ax=axes.flat[i]
        z=comp[(comp.B=='DCNS')&(comp.percent==pct)].set_index('A')
        bars=ax.bar([0,1],z.loc[['D_NN','Two'],'Jaccard'],width=.54,color=['#a6cee3','#4483ae'],edgecolor='black',lw=.6)
        ax.bar_label(bars,fmt='%.3f',padding=2,fontsize=9)
        ax.set(ylim=(0,1.17),yticks=[0,.25,.5,.75,1],xticks=[0,1],xticklabels=['DNN','Two-component'])
        if i%4==0: ax.set_ylabel('Jaccard index')
        ax.set_title(f"Top {pct}% (n = {int(z.n.iloc[0])})",fontsize=10)
        overlap_row=z.loc['Two']
        for y,key,title in [(-.26,'B_only','In'),(-.39,'A_only','Out')]:
            ids=str(overlap_row[key]).replace('|',', ') or 'None'
            ax.text(.02,y,title+': '+ids,transform=ax.transAxes,fontsize=9)
    ax=axes.flat[7]
    z=comp[(comp.A=='Two')&(comp.B=='DCNS')]
    ax.plot(z.percent,z.replaced_percent,'o-',color='#1f77b4',ms=4)
    for overlap_row in z.itertuples():
        ax.annotate(f'{overlap_row.replaced_percent:.1f}',(overlap_row.percent,overlap_row.replaced_percent),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
    ax.set(xticks=thresholds,ylim=(-2,35),xlabel='Selection threshold (%)',ylabel='Replaced (%)')
    for i,ax in enumerate(axes.flat):
        ax.text(-.18,1.05,'ABCDEFGH'[i],weight='bold',transform=ax.transAxes,fontsize=11)
    output(f,'09_threshold_panels')
    progress.start('Checking exports and recording execution metadata')
    expected=['00_Tanimoto_matrix.csv', '00_full_ranking.csv', '01_summary.csv', '02_overlap.csv', '03_rankings.csv', '04_entered_removed.csv', '04_selection_union.csv', '05_neighbors.csv', '06_all_7503_pairs.csv', '06_matched_pairs.csv', '06_rank_reversals.csv', '07_rank_reversals.pdf', '07_rank_reversals.png', '08_cutoff_changes.pdf', '08_cutoff_changes.png', '09_threshold_panels.pdf', '09_threshold_panels.png', '10_structural_changes.pdf', '10_structural_changes.png', '11_structural_diversity.pdf', '11_structural_diversity.png', '12_patent_coverage.pdf', '12_patent_coverage.png', '13_local_score_shifts.pdf', '13_local_score_shifts.png', '13_pair_plot_data.csv', '14_pair_profiles.pdf', '14_pair_profiles.png', '14_pair_thresholds.csv', '14_profile_values.csv', '14_reversals_by_similarity.csv', 'README.txt']
    missing=[name for name in expected if not destination(name).is_file() or destination(name).stat().st_size==0]
    check(not missing, 'Missing results: '+str(missing))
    print('Completed: 15 CSV files, 8 PDF figures, 8 PNG figures and README.txt in',out)


    write_seed_manifest(out, calibration_seed=args.seed, calibration_n=len(anchors), k=args.k)
    def provenance(path):
        if path is None:
            return None
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
    manifest = {
        'step': '7', 'status': 'complete',
        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'parameters': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'inputs': {'dataset': provenance(data), 'patent_comparison': provenance(pat), 'step5_scores': provenance(scores),
                   'step5_manifest': provenance(manifest_path) if upstream is not None else None},
        'script': provenance(Path(__file__).resolve()),
        'versions': {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
                     'pandas': pd.__version__, 'matplotlib': matplotlib.__version__, 'rdkit': rdBase.rdkitVersion},
        'query_n': len(q), 'query_groups': {key: int(value) for key, value in q.method.value_counts().items()},
        'reference_n': len(r), 'anchors_n': len(anchors), 'density_baseline': base,
        'maximum_dcns_deviation': float(err.max()), 'step5_cross_check': scores is not None,
        'fingerprint': {'name': 'ECFP4', 'radius': 2, 'bits': 2048},
        'thresholds_percent': thresholds, 'tie_policy': 'stable Step 1 row order; exact selection sizes rounded up',
        'pair_rule': 'equal scaffold absence indicator; absolute D_NN gap <= 0.01; strict reversals exclude ties',
        'patent_analogue_threshold': 0.70, 'ranking_uses_patent_information': False,
        'anchor_inchikeys': r.iloc[anchors].inchikey.tolist(),
        'outputs': [str(destination(name).relative_to(out)) for name in expected],
    }
    manifest_file = result_file(out, '99 - execution metadata', 'run_manifest.json')
    temporary = manifest_file.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    temporary.replace(manifest_file)
    progress.finish()


if __name__ == "__main__":
    main()
