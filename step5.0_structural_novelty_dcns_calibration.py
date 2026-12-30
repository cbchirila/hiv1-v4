#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone noutate Step 5: all original novelty analyses plus DCNS calibration.

Run:
    python step5.0_structural_novelty_dcns_calibration.py --data-dir . --strict-counts
Output: results - step5.0/ (default)

Requires the saved Step 1 registry; novelty and calibration share the same records.
Requires Python scientific packages used by Step 1 and novelty_unified.
"""
from step0d_result_layout import result_file, result_root
from step0c_pipeline_config import DEFAULT_SEED
import sys
import types


# Compatibility adapter for callers that import STEP1 from this module.
from pathlib import Path
from step0e_molecular_registry import dcns_registry
STEP1 = types.SimpleNamespace(HERE=Path(__file__).resolve().parent)
STEP1.build_dataset = lambda: dcns_registry(STEP1.HERE)


import step0f_dcns_core as CORE
import step0g_dcns_calibration as CAL

# ===== Unified orchestration =====
import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path
import numpy as np
import pandas as pd

STAGES = ('pairwise','dcns','rare','hier_ood','network','dcmn','calibration')



def noutate_dcns_validation(calibration_dir, seed=DEFAULT_SEED, n_boot=2000, n_perm=5000):
    """AIM–CM DCNS inference, component attribution and weight robustness.

    Uses the SAME per-molecule scores and reference density baseline already
    calculated by the calibration stage. Does not repeat Step 1 curation.
    """
    from scipy import stats as scipy_stats
    import matplotlib.pyplot as plt
    cdir=Path(calibration_dir)
    dat=pd.read_csv(cdir/'dcns_reference_calibrated.csv')
    lit=dat.loc[dat.group.isin(['AIM','CM'])].copy()
    aim=lit.loc[lit.group=='AIM']; cm=lit.loc[lit.group=='CM']
    if aim.empty or cm.empty: raise ValueError('Both AIM and CM required for validation')
    rng=np.random.default_rng(seed)
    a=aim.DCNS_original.to_numpy(float); b=cm.DCNS_original.to_numpy(float)
    delta=float((np.count_nonzero(a[:,None]>b[None,:])-np.count_nonzero(a[:,None]<b[None,:]))/(len(a)*len(b)))
    boots=np.array([np.median(rng.choice(a,len(a),replace=True))-np.median(rng.choice(b,len(b),replace=True)) for _ in range(n_boot)])
    perm=np.r_[a,b]; observed=float(np.median(a)-np.median(b)); ge=0
    for _ in range(n_perm):
        q=rng.permutation(perm)
        ge+=abs(np.median(q[:len(a)])-np.median(q[len(a):]))>=abs(observed)-1e-12
    # The score is a weighted sum. Component MEAN differences decompose exactly;
    # median differences do not, so avoid attributing median shifts additively.
    components={'NN distance':1-lit.S_NN.to_numpy(float),
                'Density deficit':lit.density_deficit.to_numpy(float),
                'Scaffold absence':lit.scaffold_absent.to_numpy(float)}
    mask=lit.group.to_numpy()=='AIM'
    weights={'NN distance':1/3,'Density deficit':1/3,'Scaffold absence':1/3}
    contrib=[]
    for name,v in components.items():
        md=float(v[mask].mean()-v[~mask].mean())
        contrib.append({'component':name,'weight':weights[name],
                        'mean_AIM':float(v[mask].mean()),'mean_CM':float(v[~mask].mean()),
                        'mean_difference_AIM_minus_CM':md,'weighted_contribution':weights[name]*md})
    pd.DataFrame(contrib).to_csv(cdir/'noutate_component_contributions.csv',index=False)
    x=np.column_stack(list(components.values()))
    raw=lit.DCNS_original.to_numpy(float)
    sensitivity=[]
    from scipy.stats import spearmanr
    for w1 in np.arange(0,1.001,.1):
        for w2 in np.arange(0,1.001-w1,.1):
            w3=1-w1-w2
            if w3 < -1e-9: continue
            v=x@np.array([w1,w2,max(0,w3)])
            rho=spearmanr(raw,v).statistic
            sensitivity.append({'w_NN':round(float(w1),3),'w_density':round(float(w2),3),
                                'w_scaffold':round(float(max(0,w3)),3),
                                'spearman_vs_original':float(rho) if np.isfinite(rho) else np.nan,
                                'mean_difference_AIM_minus_CM':float(v[mask].mean()-v[~mask].mean()),
                                'median_difference_AIM_minus_CM':float(np.median(v[mask])-np.median(v[~mask]))})
    ws=pd.DataFrame(sensitivity)
    ws.to_csv(cdir/'noutate_weight_simplex_sensitivity.csv',index=False)
    results={'n_AIM':len(a),'n_CM':len(b),'median_difference_AIM_minus_CM':observed,
             'mean_difference_AIM_minus_CM':float(a.mean()-b.mean()),
             'bootstrap_95CI_median_difference':np.quantile(boots,[.025,.975]).tolist(),
             'cliffs_delta_AIM_vs_CM':delta,
             'permutation_p_median_difference':float((ge+1)/(n_perm+1)),
             'fraction_weight_settings_positive_mean_difference':float((ws.mean_difference_AIM_minus_CM>0).mean()),
             'fraction_weight_settings_positive_median_difference':float((ws.median_difference_AIM_minus_CM>0).mean()),
             'n_weight_settings':len(ws),
             'interpretation':'Descriptive structural novelty relative to shared reference; not antiviral activity or causal AI effect.',
             'limitations':['Weight grid is sensitivity analysis, not independent validation.',
                            'Scaffold absence is part of DCNS and cannot validate it independently.',
                            'Reference percentile is monotone in DCNS and cannot improve its ranking.',
                            'OOD agreement is convergent evidence only; it is not ground truth.']}
    (cdir/'noutate_validation_statistics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    figs=cdir/'figures';figs.mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    axs[0].boxplot([b,a],tick_labels=['CM','AIM'],showfliers=True)
    axs[0].set(ylabel='DCNS',title='AIM–CM structural novelty')
    axs[1].hist(boots,bins=35,alpha=.8)
    axs[1].axvline(0,color='black',linestyle='--',linewidth=1)
    axs[1].set(xlabel='Bootstrap median difference (AIM − CM)',ylabel='Replicates',title='Uncertainty in group difference')
    fig.tight_layout();fig.savefig(figs/'fig_noutate_dcns_effect_uncertainty.png',dpi=300);fig.savefig(figs/'fig_noutate_dcns_effect_uncertainty.pdf');plt.close(fig)
    # noutate: separate the signed AIM-CM decomposition from weight robustness.
    # Panel A: diverging contribution plot; Panel B: ternary weight simplex,
    # each dot is one weight combination and color shows Spearman agreement.
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.3),
                            gridspec_kw={'width_ratios': [1.0, 1.25]})
    cc = pd.DataFrame(contrib)
    labels = {'NN distance': 'Nearest-neighbor distance',
              'Density deficit': 'Local-density deficit',
              'Scaffold absence': 'Scaffold absence'}
    names = [labels.get(str(v), str(v)) for v in cc['component']]
    values = cc['weighted_contribution'].to_numpy(dtype=float)
    ypos = np.arange(len(values))
    colors = ['#4477AA' if v >= 0 else '#CC6677' for v in values]
    axs[0].axvline(0, color='#333333', lw=1)
    axs[0].hlines(ypos, 0, values, color=colors, lw=3)
    axs[0].scatter(values, ypos, c=colors, s=65, zorder=3)
    axs[0].set_yticks(ypos, names)
    axs[0].invert_yaxis()
    span = max(float(np.max(np.abs(values))), 0.005)
    axs[0].set_xlim(-span*0.35, span*1.35)
    for y, v in zip(ypos, values):
        axs[0].annotate(f'{v:+.4f}', (v, y), xytext=(6 if v >= 0 else -6, 0),
                        textcoords='offset points', va='center',
                        ha='left' if v >= 0 else 'right', fontsize=9)
    axs[0].set_xlabel('Weighted contribution to mean DCNS difference (AIM − CM)')
    axs[0].set_title('A  |  Why do the group means differ?', loc='left', weight='bold')
    axs[0].spines[['top', 'right']].set_visible(False)

    # Equilateral triangle vertices: NN=(0,0), density=(1,0), scaffold=(0.5,sqrt(3)/2).
    # A point's position encodes all three weights (which sum to one).
    h = np.sqrt(3.0)/2.0
    xx = ws['w_density'].to_numpy(float) + 0.5*ws['w_scaffold'].to_numpy(float)
    yy = h*ws['w_scaffold'].to_numpy(float)
    rho = ws['spearman_vs_original'].to_numpy(float)
    valid = np.isfinite(rho)
    axs[1].plot([0,1,.5,0], [0,0,h,0], color='#555555', lw=1.1)
    pts = axs[1].scatter(xx[valid], yy[valid], c=rho[valid], cmap='viridis',
                         vmin=0, vmax=1, s=60, edgecolors='white', linewidths=.35)
    # Highlight the equal-weight point.
    original_x = 0.5
    original_y = h/3
    axs[1].scatter([original_x], [original_y], marker='*', s=260,
                   color='#D55E00', edgecolors='black', linewidths=.6, zorder=5)
    axs[1].annotate('DCNS (Eq. 4)', (original_x, original_y),
                    xytext=(10, -16), textcoords='offset points', fontsize=9)
    axs[1].text(-.04, -.045, 'NN = 1', ha='center', va='top', fontsize=9)
    axs[1].text(1.04, -.045, 'Density = 1', ha='center', va='top', fontsize=9)
    axs[1].text(.5, h+.045, 'Scaffold = 1', ha='center', va='bottom', fontsize=9)
    axs[1].set_xlim(-.13, 1.13)
    axs[1].set_ylim(-.12, h+.12)
    axs[1].set_aspect('equal', adjustable='box')
    axs[1].axis('off')
    axs[1].set_title('B  |  How sensitive is molecular ranking to weights?',
                     loc='left', weight='bold')
    cb = fig.colorbar(pts, ax=axs[1], shrink=.72, pad=.04)
    cb.set_label('Spearman ρ vs DCNS (Eq. 4)')
    fig.suptitle('DCNS component contributions and weight sensitivity',
                 weight='bold', fontsize=14)
    fig.text(.5, .012,
             'A: exact mean decomposition (not a superiority test).  '
             'B: high rank agreement indicates stability, not incremental validity.',
             ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=[0,.04,1,.94])
    fig.savefig(figs/'fig_noutate_dcns_components_robustness.png', dpi=300,
                bbox_inches='tight')
    fig.savefig(figs/'fig_noutate_dcns_components_robustness.pdf',
                bbox_inches='tight')
    plt.close(fig)
    return results

def noutate_four_experiments(df, out, k_values=(5,10,20,30), n_resamples=30, seed=DEFAULT_SEED, primary_k=10):
    """noutate diagnostic experiments. Step 1 data are used unchanged.

    Reference calibration is not an independent ground truth. Scaffold-holdout
    is explicitly a stress test, not independent validation of scaffold novelty.
    """
    from rdkit import DataStructs
    from scipy.stats import spearmanr, mannwhitneyu
    from sklearn.metrics import roc_auc_score
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    import matplotlib.pyplot as plt
    od=out/'09 - novelty diagnostics'; od.mkdir(exist_ok=True)
    figs=od/'figures'; figs.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed)
    lit=df[df['set']=='literature'].reset_index(drop=True)
    ref=df[df['set'].isin(('approved','chembl','DrugCentral'))].drop_duplicates('inchikey').reset_index(drop=True)
    if not {'AIM','CM'}.issubset(set(lit.group)) or len(ref)<50:
        raise ValueError('Diagnostics require AIM, CM and at least 50 reference compounds')
    qfps=[CORE.ecfp4(x) for x in lit.smiles]
    rfps=[CORE.ecfp4(x) for x in ref.smiles]
    if any(f is None for f in qfps+rfps): raise ValueError('Invalid fingerprint in curated Step 1 data')
    qkeys=lit.inchikey.astype(str).to_numpy()
    rkeys=ref.inchikey.astype(str).to_numpy()
    qsc=[CORE.get_murcko(x) for x in lit.smiles]
    rsc=np.array([CORE.get_murcko(x) for x in ref.smiles],dtype=object)
    # Single cached similarity matrix; no forbidden ChEMBL-DrugCentral comparison.
    sims=np.asarray([DataStructs.BulkTanimotoSimilarity(f,rfps) for f in qfps],dtype=np.float64)
    sims[qkeys[:,None]==rkeys[None,:]]=-1.0
    aim=(lit.group.to_numpy()=='AIM'); cm=~aim
    weights=np.full(3, 1/3)
    def terms(col_idx,k,base):
        sub=sims[:,col_idx]
        kk=min(k,len(col_idx))
        top=np.partition(sub,-kk,axis=1)[:,-kk:]
        nn=np.maximum(top.max(axis=1),0)
        loc=np.maximum(top,0).mean(axis=1)
        scset=set(rsc[col_idx])-{''}
        sc_keys={}
        for j in col_idx: sc_keys.setdefault(rsc[j],set()).add(rkeys[j])
        nov=np.array([int(bool(x) and not (sc_keys.get(x,set())-{key})) for x,key in zip(qsc,qkeys)],float)
        return np.column_stack((1-nn,np.clip(1-loc/max(base,1e-6),0,1),nov))
    # Use same reference density baseline as existing calibration for k=10.
    calfile=out/'07 - calibration'/'statistics.json'
    if not calfile.exists(): raise FileNotFoundError('Run calibration before diagnostics')
    calstats=json.loads(calfile.read_text())
    base0=float(calstats['density_baseline'])
    allidx=np.arange(len(ref))
    baseline_terms=terms(allidx,primary_k,base0)
    baseline_scores=baseline_terms@weights
    rows=[]
    # Experiment 1: vary k; estimate baseline at each k from a fixed random
    # reference sample against the FULL reference, with self exclusion.
    probe=np.random.default_rng(seed).choice(len(ref),size=calstats['n_reference_calibration'],replace=False)
    for k in sorted(set(k_values)):
        probe_loc=[]
        for j in probe:
            v=np.asarray(DataStructs.BulkTanimotoSimilarity(rfps[j],rfps),dtype=float)
            v[rkeys==rkeys[j]]=-1
            kk=min(k,len(v))
            probe_loc.append(np.maximum(np.partition(v,-kk)[-kk:],0).mean())
        base=base0 if k==primary_k else float(np.median(probe_loc))
        t=terms(allidx,k,base); score=t@weights
        rho=spearmanr(baseline_scores,score).statistic
        rows.append({'k':k,'reference_baseline':base,'spearman_vs_k10':rho,
                     'mean_difference_AIM_minus_CM':score[aim].mean()-score[cm].mean(),
                     'median_difference_AIM_minus_CM':np.median(score[aim])-np.median(score[cm]),
                     'median_AIM':np.median(score[aim]),'median_CM':np.median(score[cm])})
    kd=pd.DataFrame(rows);kd.to_csv(od/'k_sensitivity.csv',index=False)
    # Experiment 2: stratified reference subsampling. The baseline is fixed to
    # isolate reference composition; a separate baseline-recalibration check is
    # included to reveal this choice.
    rr=[]
    refsets=ref['set'].to_numpy()
    for b in range(n_resamples):
        idx=np.concatenate([rng.choice(np.where(refsets==ss)[0],size=max(1,int(.7*np.sum(refsets==ss))),replace=False)
                            for ss in ('approved','chembl','DrugCentral') if np.any(refsets==ss)])
        t=terms(idx,primary_k,base0); v=t@weights
        rr.append({'replicate':b,'n_reference':len(idx),'spearman_vs_full':spearmanr(v,baseline_scores).statistic,
                   'mean_difference_AIM_minus_CM':v[aim].mean()-v[cm].mean(),
                   'median_difference_AIM_minus_CM':np.median(v[aim])-np.median(v[cm]),
                   'fraction_novel_scaffolds':t[:,2].mean()})
    rd=pd.DataFrame(rr);rd.to_csv(od/'reference_resampling.csv',index=False)
    # Experiment 3: prospective reference holdout. A scaffold-held-out group is
    # compared with a random holdout group, using the same reference size.
    # This is a controlled stress test, NOT independent validation because
    # scaffold absence is itself a DCNS component.
    hrows=[]
    unique_sc, sc_count=np.unique(rsc,return_counts=True)
    eligible=unique_sc[(unique_sc!='') & (sc_count>=2)]
    if len(eligible)>=5:
        for rep in range(min(n_resamples,20)):
            chosen=set(rng.choice(eligible,size=max(1,int(.12*len(eligible))),replace=False))
            test_sc=np.where(np.isin(rsc,list(chosen)))[0]
            pool=np.where(~np.isin(rsc,list(chosen)))[0]
            if len(test_sc)<10 or len(pool)<50: continue
            n=min(150,len(test_sc),max(1,len(pool)//4))
            test_sc=rng.choice(test_sc,size=n,replace=False)
            random_test=rng.choice(pool,size=n,replace=False)
            train=np.setdiff1d(pool,random_test)
            # Use identical training reference for both holdout types.
            train_fps=[rfps[j] for j in train]
            train_keys=rkeys[train]
            train_sc=set(rsc[train])-{''}
            for typ,ids in [('scaffold_holdout',test_sc),('random_holdout',random_test)]:
                for j in ids:
                    v=np.asarray(DataStructs.BulkTanimotoSimilarity(rfps[j],train_fps),dtype=float)
                    v[train_keys==rkeys[j]]=-1
                    kk=min(primary_k,len(v)); top=np.maximum(np.partition(v,-kk)[-kk:],0)
                    nn=float(top.max());loc=float(top.mean())
                    nov=int(bool(rsc[j]) and rsc[j] not in train_sc)
                    hrows.append({'replicate':rep,'type':typ,'id':str(rkeys[j]),'NN_distance':1-nn,
                                  'density_deficit':float(np.clip(1-loc/max(base0,1e-9),0,1)),
                                  'scaffold_absent':nov,
                                  'DCNS':CORE.dcns_score(nn, loc, base0, nov)})
    hd=pd.DataFrame(hrows)
    if not hd.empty:
        hd.to_csv(od/'controlled_scaffold_holdout.csv',index=False)
        metrics=[]
        for rep,g in hd.groupby('replicate'):
            y=(g.type=='scaffold_holdout').astype(int).to_numpy()
            for metric in ('DCNS','NN_distance','density_deficit','scaffold_absent'):
                if len(np.unique(y))==2:
                    metrics.append({'replicate':rep,'metric':metric,'auc':roc_auc_score(y,g[metric])})
        pd.DataFrame(metrics).to_csv(od/'controlled_holdout_auc.csv',index=False)
        # Paired benchmark across identical held-out molecules and splits.
        # IMPORTANT: scaffold-absence is the defining condition of this stress test;
        # therefore this AUC cannot establish independent DCNS superiority.
        aucdf=pd.DataFrame(metrics)
        aucsummary=[]
        for metric,sub in aucdf.groupby('metric'):
            vals=sub.auc.to_numpy(float)
            boot=np.array([rng.choice(vals,size=len(vals),replace=True).mean()
                           for _ in range(1500)])
            aucsummary.append({'metric':metric,'mean_AUC':float(vals.mean()),
                               'bootstrap_95CI_low':float(np.percentile(boot,2.5)),
                               'bootstrap_95CI_high':float(np.percentile(boot,97.5)),
                               'n_splits':len(vals)})
        aucsummary=pd.DataFrame(aucsummary).sort_values('mean_AUC')
        aucsummary.to_csv(od/'controlled_holdout_auc_bootstrap_summary.csv',index=False)
        fig,ax=plt.subplots(figsize=(7.4,4.5))
        yy=np.arange(len(aucsummary))
        xx=aucsummary.mean_AUC.to_numpy()
        ax.errorbar(xx,yy,xerr=np.vstack([xx-aucsummary.bootstrap_95CI_low.to_numpy(),
                    aucsummary.bootstrap_95CI_high.to_numpy()-xx]),fmt='o',capsize=4,
                    color='#315f86',markersize=7)
        ax.set_yticks(yy,aucsummary.metric.str.replace('_',' ',regex=False))
        ax.axvline(.5,color='#888',ls='--',lw=1)
        ax.set(xlim=(0,1.03),xlabel='Scaffold-holdout stress-test AUC (95% bootstrap CI)',
               title='Controlled stress test — not independent validation')
        ax.grid(axis='x',alpha=.15);fig.tight_layout()
        fig.savefig(figs/'fig_noutate_benchmark_auc.png',dpi=300)
        fig.savefig(figs/'fig_noutate_benchmark_auc.pdf');plt.close(fig)
        # Paired within-split differences quantify whether a composite beats NN alone
        # on this particular test, not whether it is generally superior.
        wide=aucdf.pivot(index='replicate',columns='metric',values='auc')
        if {'DCNS','NN_distance'}.issubset(wide.columns):
            diff=(wide.DCNS-wide.NN_distance).dropna().to_numpy()
            boot=np.array([rng.choice(diff,size=len(diff),replace=True).mean()
                           for _ in range(1500)])
            (od/'benchmark_paired_difference.json').write_text(json.dumps({
                'contrast':'DCNS minus NN_distance',
                'mean_AUC_difference':float(diff.mean()),
                'bootstrap_95CI':np.percentile(boot,[2.5,97.5]).tolist(),
                'n_splits':len(diff),
                'limitation':'Scaffold-holdout criterion is part of DCNS; not an independent superiority test.'
            },indent=2),encoding='utf-8')

    # Experiment 4: incremental ranking, independent algorithmic OOD agreement,
    # and discordance. IF/LOF are convergent comparators, NOT ground truth.
    X=np.asarray([CORE.fp_to_numpy(f) for f in rfps],dtype=np.float32)
    Q=np.asarray([CORE.fp_to_numpy(f) for f in qfps],dtype=np.float32)
    iso=IsolationForest(n_estimators=300,random_state=seed,n_jobs=-1).fit(X)
    lof=LocalOutlierFactor(n_neighbors=min(20,len(X)-1),novelty=True,n_jobs=-1).fit(X)
    ifscore=-iso.decision_function(Q); lofscore=-lof.score_samples(Q)
    variants={'DCNS':baseline_scores,'NN_only':baseline_terms[:,0],
              'density_only':baseline_terms[:,1],'scaffold_only':baseline_terms[:,2],
              'NN_plus_density':baseline_terms[:, :2].mean(axis=1)}
    inc=[]
    for name,v in variants.items():
        inc.append({'variant':name,'rho_with_IsolationForest':spearmanr(v,ifscore).statistic,
                    'rho_with_LOF':spearmanr(v,lofscore).statistic,
                    'AIM_minus_CM_mean':float(v[aim].mean()-v[cm].mean())})
    pd.DataFrame(inc).to_csv(od/'incremental_ood_concordance.csv',index=False)
    # Top 10% discordance examples: DCNS vs average OOD percentile.
    from scipy.stats import rankdata
    dc_rank=rankdata(baseline_scores)/len(baseline_scores)
    ood_rank=(rankdata(ifscore)+rankdata(lofscore))/(2*len(baseline_scores))
    ex=lit[['id','group','inchikey','smiles']].copy()
    ex['DCNS']=baseline_scores;ex['IF_OOD']=ifscore;ex['LOF_OOD']=lofscore
    ex['DCNS_percentile_within_literature']=dc_rank
    ex['OOD_mean_percentile_within_literature']=ood_rank
    ex['absolute_rank_disagreement']=abs(dc_rank-ood_rank)
    ex.sort_values('absolute_rank_disagreement',ascending=False).to_csv(od/'ood_discordance_molecules.csv',index=False)
    # Incremental information is NOT proved by correlation with OOD; include
    # partial rank association controlling NN-only as an explicit diagnostic.
    from scipy.stats import rankdata
    def partial_rank(y,x,z):
        yr=rankdata(y);xr=rankdata(x);zr=rankdata(z)
        Z=np.column_stack([np.ones(len(zr)),zr])
        a=yr-Z@np.linalg.lstsq(Z,yr,rcond=None)[0]
        b=xr-Z@np.linalg.lstsq(Z,xr,rcond=None)[0]
        return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else np.nan
    partial={'partial_rank_DCNS_IF_given_NN':partial_rank(baseline_scores,ifscore,baseline_terms[:,0]),
             'partial_rank_DCNS_LOF_given_NN':partial_rank(baseline_scores,lofscore,baseline_terms[:,0]),
             'note':'Exploratory convergent evidence only; no independent novelty labels.'}
    (od/'incremental_partial_rank.json').write_text(json.dumps(partial,indent=2),encoding='utf-8')
    # Four distinct questions; avoid bars/histograms with truncated near-one axes.
    fig,axes=plt.subplots(2,2,figsize=(13.5,9.2),layout='constrained')
    ax=axes[0,0]
    kdplot=kd.sort_values('k')
    ax.plot(kdplot.k,1-kdplot.spearman_vs_k10,'o-',color='#336b98',lw=2,ms=7)
    ax.axhline(0,color='#888888',lw=1,ls='--')
    ax.set_xticks(kdplot.k)
    ax.set(xlabel='Number of neighbors (k)',ylabel='Rank disagreement (1 − Spearman ρ)',
           title='A  |  Neighborhood sensitivity')
    ax.grid(axis='y',alpha=.2)
    ax.text(.02,.97,'Lower = more stable; reference: k = 10',transform=ax.transAxes,
            va='top',fontsize=9,color='#555555')
    ax=axes[0,1]
    rv=rd.spearman_vs_full.dropna().to_numpy(float)
    yy=np.arange(len(rv))
    ax.scatter(rv,yy,s=26,alpha=.65,color='#336b98',label='Resampled reference')
    if len(rv):
        lo,med,hi=np.percentile(rv,[2.5,50,97.5])
        ax.axvspan(lo,hi,color='#b8d5e8',alpha=.4,label='2.5–97.5% range')
        ax.axvline(med,color='#a34b40',lw=1.8,label=f'Median ρ = {med:.4f}')
        ax.set_xlim(min(.98,rv.min()-.001),1.001)
    ax.set(xlabel='Spearman ρ vs complete reference',ylabel='Resampling replicate',
           title='B  |  Reference subsampling (70% per collection)')
    ax.legend(loc='lower right',fontsize=8,frameon=False)
    ax.grid(axis='x',alpha=.15)
    ax=axes[1,0]
    if not hd.empty:
        ss=pd.read_csv(od/'controlled_holdout_auc_bootstrap_summary.csv')
        order=['NN_distance','density_deficit','scaffold_absent','DCNS']
        available=set(ss['metric'])
        ss=ss.set_index('metric').reindex([x for x in order if x in available]).reset_index()
        y=np.arange(len(ss))
        mid=ss.mean_AUC.to_numpy(float)
        lo=ss.bootstrap_95CI_low.to_numpy(float)
        hi=ss.bootstrap_95CI_high.to_numpy(float)
        colors=['#336b98' if x!='DCNS' else '#ba654a' for x in ss.metric]
        for j in range(len(ss)):
            ax.errorbar(mid[j],y[j],xerr=[[max(0,mid[j]-lo[j])],[max(0,hi[j]-mid[j])]],
                        fmt='o',color=colors[j],markersize=7,capsize=4,lw=1.8)
        ax.set_yticks(y, [({'scaffold_absent': 'Bemis–Murcko scaffold absence', 'NN_distance': 'NN distance', 'density_deficit': 'Density deficit', 'DCNS': 'DCNS'}.get(metric, metric)) for metric in ss.metric])
        ax.set_xlim(0.4,1.03)
        ax.axvline(.5,color='#888',ls='--',lw=1)
    else:
        ax.text(.5,.5,'Insufficient eligible scaffold holdouts',ha='center',va='center',transform=ax.transAxes)
    ax.set(xlabel='AUC (mean and 95% split-bootstrap CI)',
           title='C  |  Scaffold holdout stress test')
    ax.grid(axis='x',alpha=.15)
    ax=axes[1,1]
    ax.scatter(dc_rank,ood_rank,s=26,alpha=.62,color='#336b98',edgecolors='none')
    ax.plot([0,1],[0,1],ls='--',color='#777',lw=1)
    rho=float(spearmanr(dc_rank,ood_rank).statistic)
    ax.text(.03,.97,f'Spearman ρ = {rho:.3f}  |  n = {len(dc_rank)}',
            transform=ax.transAxes,va='top',fontsize=10)
    ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),
           xlabel='DCNS rank percentile within Literature',
           ylabel='Mean IF / LOF rank percentile',
           title='D  |  Agreement with complementary OOD algorithms')
    ax.set_aspect('equal',adjustable='box')
    ax.grid(alpha=.12)
    fig.suptitle('Chemical novelty score: stability, stress test and OOD concordance',fontsize=15)
    fig.text(0.5, 0.006, 'Panel C is a controlled stress test, not independent validation: scaffold absence is a component of DCNS.',
             ha='center', va='bottom', fontsize=9, color='#555555')
    fig.savefig(figs/'fig_noutate_four_experiments.png',dpi=300,bbox_inches='tight')
    fig.savefig(figs/'fig_noutate_four_experiments.pdf',bbox_inches='tight')
    plt.close(fig)
    manifest={'k_values':list(sorted(set(k_values))),'reference_resamples':n_resamples,
              'reference_fraction':0.7,'reference_density_baseline_fixed_for_resampling':base0,
              'holdout_is_not_independent_ground_truth':True,
              'OOD_is_not_independent_ground_truth':True,
              'note':'Step 1 curation unchanged. Pooled reference policy unchanged; direct pairwise DCNS includes ChEMBL and DrugCentral.'}
    (od/'diagnostics_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return {'k_sensitivity_completed':True,'reference_resampling_completed':True,
            'scaffold_holdout_completed':not hd.empty,'incremental_ood_completed':True}

# =============================================================================
# STAGE 8: noutate NOVELTY EXTENSIONS (no AIM/CM-driven fitting)
# =============================================================================
def publication_networks(lit, refs, groups, keys, ref_sets, sim, original_scores, outdir, seed=DEFAULT_SEED, tc_min=0.50, tc_strong=0.70, neighbors_per_set=3):
    """Reference-anchored, interpretable 5-group networks; no reference-reference edges.

    Each literature query is retained. For each eligible reference SET,
    keep up to `neighbors_per_set` distinct top matches with Tc >= tc_min.
    This is a sparsified similarity graph, not a complete threshold graph.
    The layout is reproducible and the full edge table is exported.
    """
    import networkx as nx
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.stats import spearmanr
    from collections import Counter
    import numpy as np
    import pandas as pd
    from pathlib import Path
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    pal={'AIM':'#6D4C91','CM':'#C94C4C','approved':'#3A78A0','chembl':'#4B9871','DrugCentral':'#E7A34C'}
    nl=len(lit); nr=len(refs)
    G=nx.Graph(); rows=[]
    for i in range(nl):
        G.add_node('L'+str(i),kind=str(groups[i]),source='literature',inchikey=str(keys[i]),score=float(original_scores[i]))
        for source in ('approved','chembl','DrugCentral'):
            eligible=np.flatnonzero((ref_sets==source)&(sim[i]>=tc_min))
            if not len(eligible):continue
            order=eligible[np.argsort(-sim[i,eligible],kind='stable')[:neighbors_per_set]]
            for j in order:
                r='R'+str(j); t=float(sim[i,j])
                if r not in G:G.add_node(r,kind=source,source='reference',inchikey=str(keys[nl+j]))
                G.add_edge('L'+str(i),r,weight=t)
                rows.append({'literature_index':i,'literature_inchikey':str(keys[i]),'group':str(groups[i]),
                             'reference_index':int(j),'reference_inchikey':str(keys[nl+j]),'reference_set':source,
                             'Tanimoto_ECFP4':t,'strong_tc_0_7':t>=tc_strong})
    edges=pd.DataFrame(rows,columns=['literature_index','literature_inchikey','group','reference_index',
                                     'reference_inchikey','reference_set','Tanimoto_ECFP4','strong_tc_0_7'])
    edges.to_csv(outdir/'07_reference_anchored_network_edges.csv',index=False)
    nx.write_graphml(G,str(outdir/'07_reference_anchored_network.graphml'))
    # Stable communities; singleton molecules remain legitimate singleton communities.
    communities=list(nx.community.louvain_communities(G,weight='weight',seed=seed))
    memberships={node:ci for ci,community in enumerate(communities) for node in community}
    memberships_df=pd.DataFrame([{'node':n,'community':memberships[n],**G.nodes[n]} for n in G.nodes])
    memberships_df.to_csv(outdir/'07_network_memberships.csv',index=False)
    summary=[]
    for ci,c in enumerate(communities):
        counts=Counter(G.nodes[n]['kind'] for n in c)
        summary.append({'community':ci,'n_nodes':len(c),**{f'n_{k}':counts.get(k,0) for k in pal},
                        'n_literature':counts['AIM']+counts['CM'],
                        'n_reference':sum(counts[x] for x in ('approved','chembl','DrugCentral'))})
    cs=pd.DataFrame(summary).sort_values('n_nodes',ascending=False)
    cs.to_csv(outdir/'07_network_community_composition.csv',index=False)
    qstats=[]
    for i in range(nl):
        node='L'+str(i); neighbors=list(G.neighbors(node)); weights=[G[node][v]['weight'] for v in neighbors]
        qstats.append({'inchikey':str(keys[i]),'group':str(groups[i]),'degree':len(neighbors),
                       'strong_neighbors_tc_ge_0_7':sum(t>=tc_strong for t in weights),
                       'max_similarity':max(weights) if weights else np.nan,
                       'community':memberships[node],
                       'has_approved_neighbor':any(G.nodes[n]['kind']=='approved' for n in neighbors),
                       'has_chembl_neighbor':any(G.nodes[n]['kind']=='chembl' for n in neighbors),
                       'has_DrugCentral_neighbor':any(G.nodes[n]['kind']=='DrugCentral' for n in neighbors)})
    pd.DataFrame(qstats).to_csv(outdir/'07_literature_network_connectivity.csv',index=False)
    # Figure A: community composition matrix (largest 24 communities with literature)
    top=cs[cs.n_literature>0].head(24).iloc[::-1]
    fig,ax=plt.subplots(figsize=(11,8.4));left=np.zeros(len(top))
    for kind in pal:
        vals=top['n_'+kind].to_numpy()
        ax.barh(range(len(top)),vals,left=left,color=pal[kind],label=kind,height=.74)
        left+=vals
    ax.set_yticks(range(len(top)),['Community '+str(x) for x in top.community]);ax.set_xlabel('Molecules per community')
    ax.set_title('Community composition | largest literature-containing communities',loc='left',fontsize=13)
    ax.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,-.07),frameon=False)
    ax.spines[['top','right']].set_visible(False);fig.tight_layout()
    fig.savefig(outdir/'07A_community_composition.png',dpi=300,bbox_inches='tight')
    fig.savefig(outdir/'07A_community_composition.pdf',bbox_inches='tight');plt.close(fig)
    # Figure B: reference-anchored molecular graph. Use all literature molecules and selected references.
    # Separate disconnected components spatially with reproducible spring layout.
    pos=nx.spring_layout(G,seed=seed,weight='weight',iterations=150,k=1.4/np.sqrt(max(G.number_of_nodes(),1)))
    fig,ax=plt.subplots(figsize=(15,12)); ax.set_facecolor('white')
    weak=[(u,v) for u,v,a in G.edges(data=True) if a['weight']<tc_strong]
    strong=[(u,v) for u,v,a in G.edges(data=True) if a['weight']>=tc_strong]
    nx.draw_networkx_edges(G,pos,edgelist=weak,width=.38,alpha=.10,edge_color='#64748B',ax=ax)
    nx.draw_networkx_edges(G,pos,edgelist=strong,width=.85,alpha=.35,edge_color='#34495E',ax=ax)
    for kind in ('DrugCentral','chembl','approved','CM','AIM'):
        nodes=[n for n in G if G.nodes[n]['kind']==kind]
        nx.draw_networkx_nodes(G,pos,nodelist=nodes,node_color=pal[kind],node_size=15 if kind in ('DrugCentral','chembl') else (29 if kind=='approved' else 78),
                               edgecolors='white' if kind in ('AIM','CM') else 'none',linewidths=.35,alpha=.84,ax=ax)
    ax.set_title(f'Reference-anchored molecular similarity network | all {nl} literature compounds',loc='left',fontsize=15)
    ax.text(.01,.01,f'{G.number_of_nodes()} nodes  |  {G.number_of_edges()} selected edges  |  {len(communities)} communities  |  ECFP4 Tc ≥ {tc_min:.2f}',
            transform=ax.transAxes,fontsize=10,color='#334155')
    ax.legend(handles=[Line2D([0],[0],marker='o',color='w',markerfacecolor=c,label=k,markersize=9) for k,c in pal.items()],
              ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.025))
    ax.axis('off');fig.tight_layout()
    fig.savefig(outdir/'07B_reference_anchored_network.png',dpi=300,bbox_inches='tight')
    fig.savefig(outdir/'07B_reference_anchored_network.pdf',bbox_inches='tight');plt.close(fig)
    # Figure C: interpretable connectivity, not an unreadable full graph
    qdf=pd.DataFrame(qstats)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.7))
    for g in ('AIM','CM'):
        vals=qdf.loc[qdf.group==g,'degree'].to_numpy()
        axes[0].hist(vals,bins=np.arange(0,max(qdf.degree.max()+2,3)),alpha=.55,color=pal[g],label=f'{g} (n={len(vals)})')
    axes[0].set_xlabel('Selected reference neighbors per literature molecule');axes[0].set_ylabel('Molecules')
    prop=np.array([[qdf.loc[qdf.group==g,'has_'+ref+'_neighbor'].mean() for ref in ('approved','chembl','DrugCentral')] for g in ('AIM','CM')])
    xx=np.arange(3);axes[1].bar(xx-.19,prop[0],width=.38,color=pal['AIM'],label='AIM');axes[1].bar(xx+.19,prop[1],width=.38,color=pal['CM'],label='CM')
    axes[1].set_xticks(xx,['Approved','ChEMBL','DrugCentral']);axes[1].set_ylim(0,1.03);axes[1].set_ylabel('Fraction with ≥1 eligible reference neighbor')
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False)
    fig.suptitle('Connectivity of AIM and CM molecules to reference collections');fig.tight_layout()
    fig.savefig(outdir/'07C_connectivity_summary.png',dpi=300,bbox_inches='tight')
    fig.savefig(outdir/'07C_connectivity_summary.pdf',bbox_inches='tight');plt.close(fig)
    (outdir/'07_network_design_notes.txt').write_text(
      f'All {nl} AIM/CM molecules are retained, including isolates. Up to '+str(neighbors_per_set)+' eligible nearest neighbors per reference collection are retained if Tc >= '+str(tc_min)+'.\n'
      'Edges are ONLY literature-to-reference. No ChEMBL–DrugCentral, ChEMBL–Approved or reference-to-reference edges.\n'
      'This is a sparsified evidence network: the number of communities and degrees depend on threshold and top-k selection.\n'
      'The largest-community chart is a subset for display, not a count of all communities.\n',encoding='utf-8')
    return {'publication_network_nodes':G.number_of_nodes(),'publication_network_edges':G.number_of_edges(),
            'publication_network_communities':len(communities),'publication_network_isolates':nx.number_of_isolates(G)}



def novelty_fingerprint(mol, name):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    if name == 'ECFP4': return gen.GetFingerprint(mol)
    if name == 'RDKit': return Chem.RDKFingerprint(mol, fpSize=2048)
    if name == 'MACCS': return MACCSkeys.GenMACCSKeys(mol)
    if name == 'Morgan_counts':
        # Unary expansion: intersection=sum(min), union=sum(max).
        fp = DataStructs.ExplicitBitVect(2048*8)
        for bit, count in gen.GetCountFingerprint(mol).GetNonzeroElements().items():
            for j in range(min(int(count),8)): fp.SetBit(int(bit)*8+j)
        return fp
    raise ValueError(name)

def stage_noutate_extensions(ds, out, k=10, seed=DEFAULT_SEED, repeats=8, calibration_n=800, n_boot=2000):
    """Four formulations + components; cross-FP; reference-size; conditional novelty.

    All primary comparisons concern the literature molecules (same reference pool).
    The ChEMBL and DrugCentral collections are pooled as *references to literature*,
    never compared to one another. Reference sampling is stratified by collection.
    """
    import math
    from scipy.stats import spearmanr, kendalltau, mannwhitneyu, rankdata
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import json
    from pathlib import Path
    od=out/'08 - novelty extensions'; od.mkdir(parents=True,exist_ok=True)
    fd=od/'figures'; fd.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed)
    lit=ds[ds['set'].eq('literature')].reset_index(drop=True)
    refs=ds[ds['set'].isin(['approved','chembl','DrugCentral'])].drop_duplicates('inchikey').reset_index(drop=True)
    if not len(lit) or not len(refs): raise ValueError('Literature and references required')
    if not lit.method.isin(['AIM','CM']).all(): raise ValueError('AIM/CM labels incomplete')
    molecules=[Chem.MolFromSmiles(s) for s in pd.concat([lit,refs]).smiles_std]
    if any(m is None for m in molecules): raise ValueError('Unparseable curated SMILES')
    nl=len(lit); nr=len(refs)
    keys=np.array(pd.concat([lit,refs]).inchikey.astype(str).tolist())
    from rdkit.Chem.Scaffolds import MurckoScaffold
    scaff=np.array([Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) for m in molecules],dtype=object)
    ref_sets=refs['set'].to_numpy()
    calidx=np.random.default_rng(seed).choice(nr,size=min(calibration_n,nr),replace=False)
    groups=lit.method.to_numpy()
    colors={'AIM':'#7445a5','CM':'#c9474b'}
    fp_specs={name: (lambda m, name=name: novelty_fingerprint(m,name))
              for name in ('ECFP4','RDKit','MACCS','Morgan_counts')}
    def correlation(a,b,kind='spearman'):
        if np.std(a)<1e-14 or np.std(b)<1e-14: return np.nan
        res=spearmanr(a,b) if kind=='spearman' else kendalltau(a,b)
        return float(res.statistic)
    def jaccard(a,b,frac=.1):
        n=max(1,int(math.ceil(len(a)*frac)))
        aa=set(np.argsort(-np.asarray(a),kind='stable')[:n]);bb=set(np.argsort(-np.asarray(b),kind='stable')[:n])
        return len(aa&bb)/len(aa|bb)
    def cliff(a,b):
        if not len(a) or not len(b):return np.nan
        return float(2*mannwhitneyu(a,b).statistic/(len(a)*len(b))-1)
    def midcdf(v,reference):
        s=np.sort(reference); lo=np.searchsorted(s,v,'left');hi=np.searchsorted(s,v,'right')
        return (0.5+0.5*(lo+hi))/(len(s)+1)
    def similarities(fps):
        # Query and reference-calibration molecules versus all eligible references.
        q=np.r_[np.arange(nl),nl+calidx]
        rfp=fps[nl:]
        sims=np.empty((len(q),nr),dtype=np.float64)
        for i,ix in enumerate(q):
            row=np.asarray(DataStructs.BulkTanimotoSimilarity(fps[ix],rfp),dtype=np.float64)
            row[keys[nl:]==keys[ix]]=-1
            sims[i]=row
        return sims
    def scores(sim,refidx,baseline=None):
        # Keep only eligible reference indices; same-InChIKey matches were masked.
        a=sim[:,refidx]
        kk=min(k,a.shape[1]); high=np.partition(a,-kk,axis=1)[:,-kk:]
        valid_n=(high>=0).sum(axis=1)
        if np.any(valid_n==0): raise ValueError("No eligible reference after key exclusion")
        nn=a.max(axis=1)
        loc=np.array([np.partition(v,-min(k,len(v)))[-min(k,len(v)):].mean() for row in a for v in [row[row>=0]]])
        if baseline is None: baseline=float(np.median(loc[nl:]))
        baseline=max(baseline,1e-6)
        scset=set(scaff[nl+refidx])-{''}
        sc_keys={}
        for j in refidx: sc_keys.setdefault(scaff[nl+j],set()).add(keys[nl+j])
        absent=np.array([float(bool(scaff[i]) and not (sc_keys.get(scaff[i],set())-{keys[i]})) for i in np.r_[np.arange(nl),nl+calidx]])
        raw=np.column_stack([1-nn,np.clip(1-loc/baseline,0,1),absent])
        z=np.column_stack([midcdf(raw[:,j],raw[nl:,j]) for j in range(3)])
        corr=pd.DataFrame(z[nl:]).corr(method='spearman').fillna(0).to_numpy(copy=True)
        np.fill_diagonal(corr,1)
        redundancy=np.abs(corr).sum(axis=1)-1
        inverse=1/(redundancy+1.0); w=inverse/inverse.sum()
        formulations={
          # Key retained for the Step 6.2 join. Its values are Eq. (4).
          'Original':CORE.dcns_score(nn,loc,baseline,absent),
          'Equal':z.mean(axis=1),
          'Redundancy-aware':z@w,
          'Geometric':np.exp(np.log(np.maximum(z,1e-8)).mean(axis=1)),
          'D_NN':raw[:,0], 'D_local':raw[:,1], 'D_scaf':raw[:,2]
        }
        return formulations,raw,z,w,baseline
    full_idx=np.arange(nr)
    allscores={};allraw={}; sim_matrices={}; baselines={};weights={}
    for fpname,make in fp_specs.items():
        print('[noutate extension] fingerprint:',fpname,flush=True)
        fps=[make(m) for m in molecules]
        sim=similarities(fps)
        sim_matrices[fpname]=sim
        formulas,raw,z,w,base=scores(sim,full_idx)
        allscores[fpname]=formulas;allraw[fpname]=raw;baselines[fpname]=base;weights[fpname]=w
    primary_file=out/'07 - calibration'/'dcns_reference_calibrated.csv'
    if primary_file.exists():
        primary_check=pd.read_csv(primary_file)
        primary_check=primary_check[primary_check['set'].eq('literature')].set_index('inchikey').loc[keys[:nl]]
        for name,col in [('Original','DCNS_original'),('Equal','DCNS_equal_calibrated'),('Redundancy-aware','DCNS_redundancy_calibrated'),('Geometric','DCNS_geometric_calibrated_diagnostic')]:
            if not np.allclose(allscores['ECFP4'][name][:nl],primary_check[col],atol=1e-9):
                raise RuntimeError(f'ECFP4 primary/extension mismatch: {name}')
    # 1. Four formulas and three individual components: full pairwise metrics.
    names=list(allscores['ECFP4']);primary=allscores['ECFP4'];rows=[]
    for a in names:
        for b in names:
            rows.append({'formula_a':a,'formula_b':b,
                'spearman':correlation(primary[a][:nl],primary[b][:nl]),
                'kendall':correlation(primary[a][:nl],primary[b][:nl],'kendall'),
                'top10_jaccard':jaccard(primary[a][:nl],primary[b][:nl])})
    pd.DataFrame(rows).to_csv(od/'01_formulas_pairwise_agreement.csv',index=False)
    row=[]
    for name in names:
        a=primary[name][:nl][groups=='AIM'];b=primary[name][:nl][groups=='CM']
        row.append({'formula':name,'median_AIM':np.median(a),'median_CM':np.median(b),
                    'cliffs_delta_AIM_vs_CM':cliff(a,b),'p_MWU_descriptive':mannwhitneyu(a,b).pvalue})
    pd.DataFrame(row).to_csv(od/'01_formulas_AIM_CM_effects.csv',index=False)
    pd.DataFrame({'component':['D_NN','D_local','D_scaf'],'reference_derived_weight':weights['ECFP4']}).to_csv(od/'01_reference_weights.csv',index=False)
    vals=np.array([[next(r['spearman'] for r in rows if r['formula_a']==a and r['formula_b']==b) for b in names] for a in names])
    fig,ax=plt.subplots(figsize=(8.7,7.5));im=ax.imshow(vals,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(len(names)),names,rotation=40,ha='right');ax.set_yticks(range(len(names)),names)
    for i in range(len(names)):
        for j in range(len(names)):ax.text(j,i,'—' if np.isnan(vals[i,j]) else f'{vals[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,label='Spearman rank correlation');ax.set_title('A | Formulation and component concordance');fig.tight_layout()
    fig.savefig(fd/'01_formulation_concordance_heatmap.png',dpi=250);fig.savefig(fd/'01_formulation_concordance_heatmap.pdf');plt.close(fig)
    # 2. Cross-fingerprint robustness, with explicit warning that counts have a different similarity scale.
    cross=[];score_rows=[]
    for fpname,formulas in allscores.items():
        for name in names:
            s=formulas[name][:nl];ref=primary[name][:nl]
            cross.append({'fingerprint':fpname,'formula':name,'spearman_vs_ECFP4':correlation(s,ref),
                          'kendall_vs_ECFP4':correlation(s,ref,'kendall'),
                          'top10_jaccard_vs_ECFP4':jaccard(s,ref)})
            for i in range(nl):score_rows.append({'inchikey':keys[i],'group':groups[i],'fingerprint':fpname,'formula':name,'score':s[i]})
    pd.DataFrame(cross).to_csv(od/'02_cross_fingerprint_robustness.csv',index=False)
    pd.DataFrame(score_rows).to_csv(od/'02_all_literature_scores_long.csv',index=False)
    # AIM-CM effects across all four representations and four formulations.
    # One Holm family of 16 two-sided MWU tests; pointwise bootstrap intervals.
    effects=[]
    brng=np.random.default_rng(seed+1701)
    if n_boot<1: raise ValueError('n_boot must be positive')
    for fpname,formulas in allscores.items():
        for name in ('Original','Equal','Redundancy-aware','Geometric'):
            v=formulas[name][:nl]
            a=v[groups=='AIM']; b=v[groups=='CM']
            if not len(a) or not len(b) or not np.isfinite(v).all():
                raise ValueError('Finite scores and both AIM/CM groups required')
            test=mannwhitneyu(a,b,alternative='two-sided',method='asymptotic')
            ai=brng.integers(len(a),size=(n_boot,len(a)))
            bi=brng.integers(len(b),size=(n_boot,len(b)))
            ab=a[ai]; bb=b[bi]
            md=np.median(ab,axis=1)-np.median(bb,axis=1)
            # Chunk to bound memory; ties contribute zero to Cliff delta.
            db=np.concatenate([np.sign(x[:,:,None]-y[:,None,:]).mean(axis=(1,2))
                               for x,y in zip(np.array_split(ab,max(1,math.ceil(n_boot/128))),
                                              np.array_split(bb,max(1,math.ceil(n_boot/128))))])
            ml,mh=np.quantile(md,[.025,.975]); dl,dh=np.quantile(db,[.025,.975])
            effects.append(dict(fingerprint=fpname,formula=name,n_AIM=len(a),n_CM=len(b),
                median_AIM=np.median(a),median_CM=np.median(b),
                median_difference_AIM_minus_CM=np.median(a)-np.median(b),
                median_difference_CI95_low=ml,median_difference_CI95_high=mh,
                cliffs_delta_AIM_vs_CM=cliff(a,b),cliffs_delta_CI95_low=dl,cliffs_delta_CI95_high=dh,
                MWU_U=test.statistic,p_MWU=test.pvalue,n_boot=n_boot))
    ef=pd.DataFrame(effects)
    order=np.argsort(ef.p_MWU.to_numpy()); m=len(order)
    adjusted=np.empty(m); adjusted[order]=np.minimum(1,np.maximum.accumulate((m-np.arange(m))*ef.p_MWU.to_numpy()[order]))
    ef['p_MWU_Holm']=adjusted
    ef.to_csv(od/'02_cross_fingerprint_AIM_CM_effects.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,8),sharey=True)
    yy=np.arange(len(ef)); labels=ef.fingerprint+' | '+ef.formula
    for ax,col,lo,hi,title in [(axes[0],'median_difference_AIM_minus_CM','median_difference_CI95_low','median_difference_CI95_high','A | Median difference'),(axes[1],'cliffs_delta_AIM_vs_CM','cliffs_delta_CI95_low','cliffs_delta_CI95_high',"B | Cliff's delta")]:
        for i,r in ef.iterrows():
            ax.plot([r[lo],r[hi]],[i,i],color='#64748b',lw=1.5)
            ax.scatter(r[col],i,color='#7445a5',s=24,zorder=3)
        ax.axvline(0,color='black',ls='--',lw=.8); ax.set_title(title); ax.set_xlabel('AIM minus CM (95% bootstrap CI)'); ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(yy,labels); axes[0].invert_yaxis(); axes[1].set_xlim(-1.05,1.05)
    fig.tight_layout(); fig.savefig(fd/'02_cross_fingerprint_AIM_CM_effects.png',dpi=300); fig.savefig(fd/'02_cross_fingerprint_AIM_CM_effects.pdf'); plt.close(fig)
    cf=pd.DataFrame(cross);shown=['Original','Equal','Redundancy-aware','Geometric']
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.7),sharey=True)
    for ax,metric,title in zip(axes,['spearman_vs_ECFP4','top10_jaccard_vs_ECFP4'],['A | Rank agreement','B | Top-decile overlap']):
        data=cf.pivot(index='formula',columns='fingerprint',values=metric).loc[shown,['ECFP4','RDKit','MACCS','Morgan_counts']]
        image=ax.imshow(data.values,vmin=0,vmax=1,cmap='viridis')
        ax.set_xticks(range(4),data.columns,rotation=25,ha='right');ax.set_yticks(range(4),shown)
        for i in range(4):
            for j in range(4):ax.text(j,i,'—' if np.isnan(data.iloc[i,j]) else f'{data.iloc[i,j]:.2f}',ha='center',va='center',color='white' if data.iloc[i,j]<.55 else 'black',fontsize=9)
        ax.set_title(title)
    fig.suptitle('Cross-fingerprint sensitivity relative to ECFP4');fig.tight_layout()
    fig.savefig(fd/'02_cross_fingerprint_heatmaps.png',dpi=250);fig.savefig(fd/'02_cross_fingerprint_heatmaps.pdf');plt.close(fig)
    # 3. Reference-size learning curves; same calibration molecules for all sizes;
    # stratified without-replacement sampling; calibration not independently re-fitted.
    fractions=[.2,.4,.6,.8,1.0];learning=[]
    full=primary
    sim=sim_matrices['ECFP4']
    for frac in fractions:
        for rep in range(repeats if frac<1 else 1):
            idx=np.concatenate([rng.choice(np.where(ref_sets==s)[0],size=max(1,int(round(frac*(ref_sets==s).sum()))),replace=False) for s in ['approved','chembl','DrugCentral']])
            idx=np.sort(idx)
            f,raw,z,w,baseline=scores(sim,idx,baseline=baselines['ECFP4'])
            for name in names:
                learning.append({'reference_fraction':frac,'replicate':rep,'reference_n':len(idx),
                  'formula':name,'spearman_vs_full':correlation(f[name][:nl],full[name][:nl]),
                  'kendall_vs_full':correlation(f[name][:nl],full[name][:nl],'kendall'),
                  'top10_jaccard_vs_full':jaccard(f[name][:nl],full[name][:nl]),
                  'AIM_CM_cliffs_delta':cliff(f[name][:nl][groups=='AIM'],f[name][:nl][groups=='CM'])})
    learn=pd.DataFrame(learning);learn.to_csv(od/'03_reference_size_learning_curves.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for ax,metric,title in zip(axes,['spearman_vs_full','top10_jaccard_vs_full'],['A | Rank stability','B | Top-decile retention']):
        for name in shown:
            v=learn[learn.formula==name].groupby('reference_fraction')[metric].agg(['median',lambda x:np.quantile(x,.025),lambda x:np.quantile(x,.975)])
            x=v.index.to_numpy();ax.plot(x,v['median'],marker='o',label=name);ax.fill_between(x,v.iloc[:,1],v.iloc[:,2],alpha=.12)
        ax.set_xlabel('Fraction of reference molecules retained');ax.set_ylabel(metric.replace('_',' '));ax.set_ylim(0,1.03);ax.set_title(title)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout()
    fig.savefig(fd/'03_reference_size_curves.png',dpi=250);fig.savefig(fd/'03_reference_size_curves.pdf');plt.close(fig)
    # 4. Scaffold-conditional novelty. No claim of conditional independence.
    absent=allraw['ECFP4'][:nl,2].astype(bool)
    conditional=[]
    for status,mask in [('Known scaffold',~absent & (scaff[:nl]!='')),('Absent scaffold',absent),('Empty scaffold',scaff[:nl]=='')]:
        for name in names:
            for g in ['AIM','CM']:
                v=primary[name][:nl][mask & (groups==g)]
                conditional.append({'scaffold_status':status,'formula':name,'group':g,'n':len(v),
                                    'median':float(np.median(v)) if len(v) else np.nan,
                                    'IQR_low':float(np.quantile(v,.25)) if len(v) else np.nan,
                                    'IQR_high':float(np.quantile(v,.75)) if len(v) else np.nan})
    pd.DataFrame(conditional).to_csv(od/'04_scaffold_conditional_descriptives.csv',index=False)
    comparisons=[]
    for status,mask in [('Known scaffold',~absent & (scaff[:nl]!='')),('Absent scaffold',absent),('Empty scaffold',scaff[:nl]=='')]:
        for name in names:
            a=primary[name][:nl][mask & (groups=='AIM')];b=primary[name][:nl][mask & (groups=='CM')]
            comparisons.append({'scaffold_status':status,'formula':name,'n_AIM':len(a),'n_CM':len(b),
                'cliffs_delta':cliff(a,b),'p_MWU_descriptive':float(mannwhitneyu(a,b).pvalue) if len(a) and len(b) else np.nan})
    pd.DataFrame(comparisons).to_csv(od/'04_scaffold_conditional_AIM_CM.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.8),sharey=True)
    for ax,(status,mask) in zip(axes,[('Known scaffold',~absent & (scaff[:nl]!='')),('Absent scaffold',absent)]):
        for j,g in enumerate(['AIM','CM']):
            v=primary['Original'][:nl][mask & (groups==g)]
            if len(v):
                ax.boxplot(v,positions=[j],widths=.42,patch_artist=True,boxprops={'facecolor':colors[g],'alpha':.5},medianprops={'color':'black'})
                ax.scatter(np.full(len(v),j)+rng.uniform(-.13,.13,len(v)),v,color=colors[g],s=15,alpha=.65)
        ax.set_xticks([0,1],[f'AIM (n={np.sum(mask & (groups=="AIM"))})',f'CM (n={np.sum(mask & (groups=="CM"))})'])
        ax.set_title(status);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('DCNS (Eq. 4)');fig.suptitle('Scaffold-conditional novelty within literature groups');fig.tight_layout()
    fig.savefig(fd/'04_scaffold_conditional.png',dpi=250);fig.savefig(fd/'04_scaffold_conditional.pdf');plt.close(fig)
    # 5. Readable network replacement: bipartite top-reference-neighbor evidence,
    # no hairball. Edges are nearest-neighbor Tanimoto similarities; no ChEMBL-DrugCentral.
    sim=sim_matrices['ECFP4'][:nl]
    edge_rows=[]
    for i in range(nl):
        valid=np.where(sim[i]>=0)[0]
        if len(valid)==0:continue
        top=valid[np.argsort(-sim[i,valid])[:3]]
        for j in top:
            edge_rows.append({'literature_inchikey':keys[i],'group':groups[i],
                'reference_inchikey':keys[nl+j],'reference_set':ref_sets[j],
                'Tanimoto_ECFP4':float(sim[i,j]),'scaffold_absent':bool(absent[i])})
    edges=pd.DataFrame(edge_rows);edges.to_csv(od/'05_literature_top3_reference_edges.csv',index=False)
    # Similarity distributions are more legible than 3,301 community hairball.
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.5))
    for ax,mask,title in zip(axes,[~absent & (scaff[:nl]!=''),absent],['Known scaffold','Absent scaffold']):
        for g in ['AIM','CM']:
            x=np.max(sim[mask & (groups==g)],axis=1) if np.any(mask & (groups==g)) else np.array([])
            if len(x):ax.hist(x,bins=np.linspace(0,1,21),alpha=.55,label=f'{g} (n={len(x)})',color=colors[g])
        ax.set_xlabel('Maximum ECFP4 Tanimoto to reference');ax.set_ylabel('Molecules');ax.set_title(title);ax.legend(frameon=False)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Readable nearest-reference evidence (replaces dense network view)');fig.tight_layout()
    fig.savefig(fd/'05_nearest_reference_similarity.png',dpi=250);fig.savefig(fd/'05_nearest_reference_similarity.pdf');plt.close(fig)
    # Publication network: all literature molecules and eligible reference neighbors.
    network_stats=publication_networks(lit,refs,groups,keys,ref_sets,sim,
        primary['Original'][:nl],fd,seed=seed)
    (od/'07_network_summary.json').write_text(json.dumps(network_stats,indent=2),encoding='utf-8')
    (od/'methods_and_limitations.json').write_text(json.dumps({
      'seed':seed,'k':k,'calibration_n':len(calidx),'reference_repeats':repeats,
      'AIM_CM_inference':'16 two-sided asymptotic MWU tests, Holm family; independent within-group molecule bootstrap, pointwise 95% percentile intervals for median difference and Cliff delta; descriptive, not external validation', 'n_boot':n_boot,
      'reference_size_fractions':fractions,
      'policy':'Literature versus approved+ChEMBL+DrugCentral; no direct ChEMBL–DrugCentral comparisons',
      'Morgan_counts':'clipped counts (8), unary binary expansion, exact min-max Tanimoto',
      'calibration':'Reference-calibration sample fixed across reference-size perturbations; percentile scales recalculated per sampled reference for descriptive comparison',
      'baseline':'Reference density baseline fixed from full ECFP4 reference in learning curves',
      'limitations':['No external novelty ground truth','Fingerprint comparisons confound representation and similarity distribution',
        'Scaffold conditional subsets may have small sample sizes','Top-decile overlap may be sensitive to ties',
        'Reference-size intervals represent resampling variability, not independent confidence intervals',
        'Scaffold absence is an explicit DCNS component','Dense global network is retained as original output, not recommended for the main text']
    },indent=2),encoding='utf-8')
    print('[noutate extension] complete:',od,flush=True)
    return {'noutate_extension_completed':True,'noutate_extension_dir':str(od)}

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--out',type=Path,default=result_root("5.0"))
    ap.add_argument('--strict-counts',action='store_true')
    ap.add_argument('--k',type=int,default=10)
    ap.add_argument('--rarity-th',type=int,default=2)
    ap.add_argument('--tc-network',type=float,default=.7)
    ap.add_argument('--net-max',type=int,default=None, help='Optional network sampling cap; default: all eligible molecules')
    ap.add_argument('--rssds-max',type=int,default=None, help='Optional RSSDS sampling cap; default: all rare scaffolds')
    ap.add_argument('--mcs-topn',type=int,default=25)
    ap.add_argument('--no-mcs',action='store_true')
    ap.add_argument('--calibration-n',type=int,default=800)
    ap.add_argument('--n-perm',type=int,default=5000)
    ap.add_argument('--n-boot',type=int,default=2000)
    ap.add_argument('--seed',type=int,default=DEFAULT_SEED)
    ap.add_argument('--diagnostic-resamples',type=int,default=30)
    ap.add_argument('--noutate-reference-repeats',type=int,default=8)
    ap.add_argument('--skip-noutate-extensions',action='store_true')
    ap.add_argument('--skip',nargs='*',choices=STAGES,default=[])
    args=ap.parse_args()
    if args.k<1 or args.rarity_th<1: ap.error('k and rarity-th must be >=1')
    if args.net_max is not None or args.rssds_max is not None:
        print('[WARNING] Optional sampling caps requested: report them explicitly in noutate.',flush=True)
    data_dir=args.data_dir.resolve(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    step1=STEP1
    step1.HERE=data_dir
    ds,report,overlap=step1.build_dataset()
    counts={str(k):int(v) for k,v in ds.groupby('set').size().items()}
    if args.strict_counts and counts != report.set_index('set').n_final.to_dict():
        raise ValueError('Step 1 registry/report counts differ')
    if 'method' not in ds or ds.loc[ds['set'].eq('literature'),'method'].isna().any():
        raise ValueError('CM_AIM.txt must be present and all literature labels assigned by Step 1')
    methods=ds.loc[ds['set'].eq('literature'),'method'].value_counts().to_dict()
    if set(methods) != {'CM', 'AIM'}:
        raise ValueError(f'Unexpected CM/AIM labels: {methods}')
    report.to_csv(result_file(out, '00 - dataset', 'step1_curation_report.csv'),index=False)
    ds.to_csv(result_file(out, '00 - dataset', 'step1_curated_dataset.csv'),index=False)
    core=CORE
    core.CALIBRATION_N=args.calibration_n
    core.RANDOM_STATE=args.seed
    # Preserve the exact Step 1 records, including cross-collection overlaps.
    df=pd.DataFrame({'set':ds['set'].astype(str),
                     'group':np.where(ds['set'].eq('literature'),ds['method'],ds['set']),
                     'id':ds['name'].astype(str),
                     'smiles':ds['smiles_std'].astype(str),
                     'inchikey':ds['inchikey'].astype(str)})
    df.to_csv(result_file(out, '00 - dataset', 'analysis_dataset_from_step1.csv'),index=False)
    core.overlap_report(df,out)
    runners={
      'pairwise':lambda:core.stage_pairwise(df,out,args.k),
      'dcns':lambda:core.stage_dcns(df,out,args.k),
      'rare':lambda:core.stage_rare(df,out,args.rarity_th,not args.no_mcs,args.mcs_topn,args.rssds_max),
      'hier_ood':lambda:core.stage_hier_ood(df,out),
      'network':lambda:core.stage_network(df,out,args.rarity_th,args.tc_network,args.net_max),
      'dcmn':lambda:core.stage_dcmn(df,out,args.k),
    }
    summary={}; errors={}
    for stage in STAGES:
        if stage in args.skip: continue
        print(f'\n===== {stage.upper()} =====',flush=True)
        try:
            if stage=='calibration':
                # Calibrated analysis imports the SAME Step 1 curation and the
                # ORIGINAL dcns_score. It writes into its own subdirectory.
                cal_args = argparse.Namespace(**vars(args))
                cal_args.out = out / '07 - calibration'
                CAL.run_calibration(ds, core, cal_args)
                summary['calibration_completed']=True
                validation=noutate_dcns_validation(out/'07 - calibration',args.seed,args.n_boot,args.n_perm)
                summary.update(noutate_four_experiments(df,out,n_resamples=args.diagnostic_resamples,seed=args.seed,primary_k=args.k))
                summary.update({'noutate_cliffs_delta':validation['cliffs_delta_AIM_vs_CM'],
                                'noutate_median_difference':validation['median_difference_AIM_minus_CM'],
                                'noutate_permutation_p':validation['permutation_p_median_difference']})
            else:
                result=runners[stage]()
                if isinstance(result,dict): summary.update(result)
                summary[stage+'_completed']=True
        except Exception as exc:
            errors[stage]=str(exc)
            traceback.print_exc()
    if not args.skip_noutate_extensions:
        try:
            summary.update(stage_noutate_extensions(ds,out,k=args.k,seed=args.seed,
                repeats=args.noutate_reference_repeats,calibration_n=args.calibration_n,n_boot=args.n_boot))
        except Exception as exc:
            errors['noutate_extensions']=str(exc)
            traceback.print_exc()
    pd.DataFrame([summary]).to_csv(result_file(out, '11 - summary', 'summary_for_paper.csv'),index=False)
    manifest={'step1_counts':counts,'step1_methods':methods,'reference_policy':core.REF_POLICY,
              'pooled_test_exclusions':['chembl-DrugCentral'], 'pairwise_exclusions':['diagonal only'],
              'source':'results - step1/01 - dataset/ro5_physicochemical_descriptors.csv (no additional filtering)',
              'original_stages':list(runners),'calibration':'reference-percentile of DCNS (Eq. 4)',
              'calibration_is_not_new_predictive_information':True,
              'rare_scaffold_sampling_cap':args.rssds_max,
              'network_molecule_sampling_cap':args.net_max,
              'full_rare_scaffold_analysis':args.rssds_max is None,
              'full_network_analysis':args.net_max is None,
              'warnings':['Original DCMN pools min-max normalization across groups with different reference sets; avoid interpreting cross-set values as directly calibrated.',
                          'Primary scaffold and neighbor novelty exclude same-InChIKey structures; combined references are deduplicated without changing curated collection counts.',
                          'RSSDS MCS computation can be slow; --no-mcs changes the analysis and must be reported.',
                          'Reference calibration percentile is monotonic in DCNS and cannot by itself improve ranking.',
                          'Statistical group differences are descriptive, not evidence of independent biological validation.'],
              'completed':{s:s not in errors and s not in args.skip for s in STAGES},'errors':errors,
              'parameters':vars(args)}
    manifest['parameters']={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    (result_file(out, '10 - execution', 'run_manifest.json')).write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nFinished. Results:',out,'\nFailures:',errors,flush=True)
    if errors: sys.exit(1)

if __name__=='__main__': main()
