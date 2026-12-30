
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 5: reference-calibrated DCNS, independent benchmarks and robustness.

Uses EXACT Step 1 data standardization and overlap policy, and reuses
the shared novelty core for the equal-weight DCNS in Eq. (4).

Invoked by step5.0_structural_novelty_dcns_calibration.py.
The curated Step 1 registry and novelty core are supplied by the orchestrator.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import mannwhitneyu, spearmanr

GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
COLORS = {'AIM':'#8f5bb7','CM':'#d64d42','Reference':'#748b92'}



def fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return GEN.GetFingerprint(mol)

def scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))

def nearest_metrics(query_idx, ref_idx, fps, keys, k):
    """Exclude same full InChIKey, including cross-set overlaps and self."""
    r_fps = [fps[i] for i in ref_idx]
    r_keys = np.array([keys[i] for i in ref_idx], dtype=object)
    nn, local = np.empty(len(query_idx)), np.empty(len(query_idx))
    for pos, i in enumerate(query_idx):
        sim = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], r_fps), dtype=float)
        sim = sim[r_keys != keys[i]]
        if sim.size == 0:
            raise ValueError('Reference empty after excluding identical InChIKeys')
        nn[pos] = sim.max()
        kk = min(k, sim.size)
        local[pos] = np.partition(sim, -kk)[-kk:].mean()
    return nn, local

def scaf_novelty(query_idx, ref_idx, scaffolds, keys):
    """Exact-scaffold absence; exclude same-key reference entries per query."""
    from collections import defaultdict
    ref_sca_keys = defaultdict(set)
    for j in ref_idx:
        if scaffolds[j]:
            ref_sca_keys[scaffolds[j]].add(keys[j])
    return np.array([int(bool(scaffolds[i]) and not (ref_sca_keys[scaffolds[i]] - {keys[i]}))
                     for i in query_idx], dtype=int)

def score(nn, loc, baseline, nov, weights):
    w1,w2,w3=weights
    d=np.clip(1-loc/max(baseline,1e-6),0,1)
    return w1*(1-nn)+w2*d+w3*nov

def boot_ci(a,b,rng,nboot=2000):
    diffs=np.empty(nboot)
    for i in range(nboot):
        diffs[i]=np.median(rng.choice(a,len(a),replace=True))-np.median(rng.choice(b,len(b),replace=True))
    return np.quantile(diffs,[.025,.975])

def perm_p(a,b,rng,nperm=5000):
    observed=abs(np.median(a)-np.median(b))
    combined=np.r_[a,b]
    count=0
    for _ in range(nperm):
        v=rng.permutation(combined)
        if abs(np.median(v[:len(a)])-np.median(v[len(a):]))>=observed-1e-12:
            count+=1
    return (count+1)/(nperm+1)

def run_calibration(dataset, core, args):
    if args.k < 1 or args.calibration_n < 50:
        raise ValueError('k>=1 and calibration-n>=50 required')
    data_dir=args.data_dir.resolve(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    figs=out/'figures'; figs.mkdir(exist_ok=True)
    rng=np.random.default_rng(args.seed)
    df=dataset.copy()
    df['group']=np.where(df['set'].eq('literature'),df['method'],df['set'])
    df.to_csv(out/'dataset_clean.csv',index=False)
    # Use the same embedded Eq. (4) implementation across analyses.
    core_path=Path(core.__file__).name
    fps=[fp(s) for s in df.smiles_std]
    scaffolds=[scaffold(s) for s in df.smiles_std]
    keys=df.inchikey.astype(str).tolist()
    sets=df['set'].tolist()
    groups=df['group'].tolist()
    lit=np.array([i for i,s in enumerate(sets) if s=='literature'],dtype=int)
    ref=df[df['set'].isin(('approved','chembl','DrugCentral'))].drop_duplicates('inchikey').index.to_numpy(dtype=int)
    # Calibration reference subset is sampled WITHOUT replacement and scored
    # against the entire reference pool with same-InChIKey exclusions.
    cal=rng.choice(ref,size=min(args.calibration_n,len(ref)),replace=False)
    all_idx=np.r_[lit,cal]
    nns,locs=nearest_metrics(all_idx,ref,fps,keys,args.k)
    novel=scaf_novelty(all_idx,ref,scaffolds,keys)
    # The density baseline is learned on reference ONLY, excluding self.
    base=float(np.median(locs[len(lit):]))
    weights=(1/3,1/3,1/3)
    raw=core.dcns_score(nns,locs,base,novel,*weights)
    check=score(nns,locs,base,novel,weights)
    if not np.allclose(raw,check,atol=1e-12):
        raise RuntimeError('Core DCNS differs from Eq. (4)')
    baseline=raw[len(lit):]
    # Empirical upper-tail probability and percentile, not hypothesis-test p-values.
    # Add-one correction avoids an exact zero probability.
    tail=np.array([(1+np.count_nonzero(baseline>=x))/(len(baseline)+1) for x in raw])
    pct=100*(1-tail)
    scored=pd.DataFrame({'set':[sets[i] for i in all_idx],
                         'group':[groups[i] if i in lit else 'Reference' for i in all_idx],
                         'inchikey':[keys[i] for i in all_idx],
                         'smiles':[df.smiles_std.iloc[i] for i in all_idx],
                         'S_NN':nns,'local_similarity_topk':locs,
                         'density_baseline_reference':base,'density_deficit':np.clip(1-locs/max(base,1e-6),0,1),
                         'scaffold_absent':novel,'DCNS_original':raw,
                         'DCNS_reference_percentile':pct,'DCNS_upper_tail_fraction':tail})
    scored.to_csv(out/'dcns_reference_calibrated.csv',index=False)
    # ===== noutate: alternative, reference-calibrated DCNS formulations =====
    # Component ECDF midranks are fitted ONLY to reference calibration molecules.
    # In particular, binary scaffold absence is treated with midranks, not
    # interpolated as a continuous chemical descriptor.
    from scipy.stats import rankdata
    component_raw = np.column_stack([
        np.clip(1-nns, 0, 1),
        np.clip(1-locs/max(base, 1e-6), 0, 1),
        novel.astype(float)
    ])
    ref_components = component_raw[len(lit):]
    n_ref = len(ref_components)
    component_names = ['NN_distance', 'local_density_deficit', 'BM_scaffold_absence']
    z = np.empty_like(component_raw, dtype=float)
    for j in range(3):
        reference_sorted = np.sort(ref_components[:, j])
        lo = np.searchsorted(reference_sorted, component_raw[:, j], side='left')
        hi = np.searchsorted(reference_sorted, component_raw[:, j], side='right')
        # Smoothed midrank CDF: reference-only calibration; avoids 0 and 1.
        z[:, j] = (0.5 + 0.5*(lo+hi))/(n_ref+1)
    # Redundancy estimated only on the reference calibration, never on AIM/CM.
    rho_components = pd.DataFrame(z[len(lit):], columns=component_names).corr(method='spearman').to_numpy()
    rho_components = np.nan_to_num(rho_components, nan=0.0)
    np.fill_diagonal(rho_components, 1.0)
    redundancy = np.sum(np.abs(rho_components), axis=1)-1.0
    eps_weight = 1.0
    inverse = 1.0/(redundancy + eps_weight)
    redundancy_weights = inverse/inverse.sum()
    dcns_equal_calibrated = z.mean(axis=1)
    dcns_redundancy_calibrated = z @ redundancy_weights
    # Geometric aggregation is diagnostic only: binary scaffold novelty can
    # dominate low values; no claim of superiority is made.
    dcns_geometric_calibrated = np.exp(np.log(np.maximum(z,1e-8)).mean(axis=1))
    for j, name in enumerate(component_names):
        scored['calibrated_'+name] = z[:,j]
    scored['DCNS_equal_calibrated'] = dcns_equal_calibrated
    scored['DCNS_redundancy_calibrated'] = dcns_redundancy_calibrated
    scored['DCNS_geometric_calibrated_diagnostic'] = dcns_geometric_calibrated
    pd.DataFrame(rho_components,index=component_names,columns=component_names).to_csv(out/'noutate_component_reference_correlations.csv')
    pd.DataFrame({'component':component_names,
                  'reference_redundancy':redundancy,
                  'reference_derived_weight':redundancy_weights,
                  'primary_weight':[1/3]*3}).to_csv(out/'noutate_formula_weights.csv',index=False)
    scored.to_csv(out/'dcns_reference_calibrated.csv',index=False)
    # All comparisons are descriptive; none is optimized to maximize AIM-CM.
    formulations = {'DCNS (Eq. 4)':raw,
                    'Equal-weight calibrated DCNS':dcns_equal_calibrated,
                    'Redundancy-aware calibrated DCNS':dcns_redundancy_calibrated,
                    'Geometric calibrated (diagnostic)':dcns_geometric_calibrated}
    comparison=[]
    for label,values in formulations.items():
        aim_values=values[:len(lit)][np.array(groups,dtype=object)[lit]=='AIM']
        cm_values=values[:len(lit)][np.array(groups,dtype=object)[lit]=='CM']
        rho_original=float(spearmanr(raw[:len(lit)],values[:len(lit)]).statistic)
        comparison.append({'formula':label,'n_AIM':len(aim_values),'n_CM':len(cm_values),
                           'median_AIM':float(np.median(aim_values)),
                           'median_CM':float(np.median(cm_values)),
                           'median_difference_AIM_minus_CM':float(np.median(aim_values)-np.median(cm_values)),
                           'spearman_vs_original':rho_original,
                           'mann_whitney_p_descriptive':float(mannwhitneyu(aim_values,cm_values).pvalue)})
    pd.DataFrame(comparison).to_csv(out/'noutate_formula_comparison_AIM_CM.csv',index=False)

    # ===== noutate: paired comparison of alternative formulas (AIM/CM) =====
    # No formula is optimized for AIM-CM separation. These are descriptive
    # robustness comparisons, NOT proof of predictive superiority.
    labels_lit = np.asarray(groups, dtype=object)[lit]
    is_aim = labels_lit == 'AIM'
    is_cm = labels_lit == 'CM'
    rng_compare = np.random.default_rng(args.seed + 911)
    n_boot_compare = args.n_boot
    n_perm_compare = args.n_perm
    original_lit = raw[:len(lit)]
    baseline_top = set(np.argsort(original_lit)[-max(1,int(np.ceil(.10*len(lit)))):].tolist())
    from scipy.stats import mannwhitneyu as _mwu
    comp_rows = []
    bootstrap_rows = []
    for formula_name, formula_scores in formulations.items():
        vals_lit = np.asarray(formula_scores[:len(lit)], dtype=float)
        a, c = vals_lit[is_aim], vals_lit[is_cm]
        obs = float(np.median(a) - np.median(c))
        boot = np.empty(n_boot_compare, dtype=float)
        for bi in range(n_boot_compare):
            boot[bi] = (np.median(rng_compare.choice(a, size=len(a), replace=True))
                        - np.median(rng_compare.choice(c, size=len(c), replace=True)))
        lo, hi = np.quantile(boot, [.025, .975])
        combined = np.r_[a,c]
        count = 0
        for _ in range(n_perm_compare):
            shuffled = rng_compare.permutation(combined)
            diff = np.median(shuffled[:len(a)]) - np.median(shuffled[len(a):])
            count += abs(diff) >= abs(obs) - 1e-12
        p_perm = (count+1)/(n_perm_compare+1)
        u = float(_mwu(a,c,alternative='two-sided').statistic)
        cliffs = 2*u/(len(a)*len(c))-1
        top = set(np.argsort(vals_lit)[-len(baseline_top):].tolist())
        overlap = len(top & baseline_top)/len(top | baseline_top)
        rho = float(spearmanr(original_lit,vals_lit).statistic)
        comp_rows.append({'formula':formula_name,'n_AIM':len(a),'n_CM':len(c),
                          'median_difference_AIM_minus_CM':obs,
                          'bootstrap_95CI_low':float(lo),'bootstrap_95CI_high':float(hi),
                          'permutation_p_two_sided':float(p_perm),
                          'cliffs_delta_AIM_vs_CM':float(cliffs),
                          'spearman_vs_original':rho,'top_10pct_jaccard_vs_original':overlap,
                          'interpretation':'Descriptive; not an independent novelty benchmark'})
        bootstrap_rows.extend({'formula':formula_name,'replicate':bi,'median_difference':float(v)}
                              for bi,v in enumerate(boot))
    comparison_df = pd.DataFrame(comp_rows)
    comparison_df.to_csv(out/'noutate_formulas_effects_bootstrap_permutation.csv',index=False)
    pd.DataFrame(bootstrap_rows).to_csv(out/'noutate_formulas_bootstrap_distributions.csv',index=False)
    # Scale-free comparison of effects (different formulas have different scales).
    fig, ax = plt.subplots(figsize=(9.5,4.8))
    yy = np.arange(len(comparison_df))
    effect = comparison_df.cliffs_delta_AIM_vs_CM.to_numpy()
    ax.scatter(effect, yy, s=65, color='#286c9c', zorder=3)
    ax.axvline(0, color='#666', linestyle='--', linewidth=1)
    ax.set_yticks(yy, ['DCNS (Eq. 4)','Equal calibrated',
                       'Redundancy-aware calibrated','Geometric (diagnostic)'])
    ax.invert_yaxis();ax.set_xlim(-1.05,1.05)
    ax.set_xlabel("Cliff's delta (AIM vs CM; scale-free effect)")
    ax.set_title('Alternative novelty formulas: AIM–CM effect sizes')
    ax.grid(axis='x',alpha=.2);fig.tight_layout()
    fig.savefig(figs/'fig_noutate_formulas_AIM_CM_effect_sizes.png',dpi=300)
    fig.savefig(figs/'fig_noutate_formulas_AIM_CM_effect_sizes.pdf');plt.close(fig)
    # Original near-unity bar chart suppressed; full concordance matrix retained.

    (out/'noutate_formula_comparison_limitations.json').write_text(json.dumps({
       'comparison':'Eq. (4), equal-weight calibrated, redundancy-aware calibrated, geometric diagnostic',
      'reference_only_weights':True,'no_AIM_CM_optimization':True,
      'interpretation':'Rank agreement, effect size, bootstrap and permutation tests do not establish superiority.',
      'scale_warning':'Raw median differences are not comparable across formula scales; use Cliff delta.',
      'benchmark_warning':'Scaffold holdout is partially circular; a genuinely independent criterion is required for claims of superiority.',
      'uncertainty_warning':'Bootstrap resamples molecules; reference-calibration uncertainty is assessed separately.'
    },indent=2),encoding='utf-8')

    (out/'noutate_formulas_methodology.json').write_text(json.dumps({
        'reference_calibration_size':int(n_ref),'reference_only_weight_estimation':True,
        'component_calibration':'smoothed empirical midrank CDF of reference-only components',
        'redundancy':'sum of absolute off-diagonal Spearman correlations of reference-calibrated components',
        'redundancy_weights':dict(zip(component_names,map(float,redundancy_weights))),
        'primary_formula':'(D_NN + D_local + D_scaf) / 3',
        'equal_formula':'mean(Z_NN,Z_local,Z_scaf)',
        'redundancy_formula':'sum(w_j*Z_j), w_j proportional to 1/(sum_{l != j}|rho_jl| + 1.0)',
        'geometric_formula_diagnostic':'exp(mean(log(max(Z_j,1e-8))))',
        'cautions':['Reference-derived weights are a heuristic, not mathematically optimal.',
                    'Calibration and weights are estimated on the same sampled reference; assess external stability.',
                    'Scaffold absence is binary; midrank calibration produces tied component values.',
                    'No formula is chosen on the basis of AIM-CM separation.',
                    'A higher correlation with DCNS (Eq. 4) is not evidence of superiority.']
    },indent=2),encoding='utf-8')
    fig, ax = plt.subplots(figsize=(9,4.8))
    plot_names=['DCNS (Eq. 4)','Equal calibrated','Redundancy-aware calibrated','Geometric (diagnostic)']
    for i,(name,values) in enumerate(formulations.items()):
        rho=float(spearmanr(raw[:len(lit)],values[:len(lit)]).statistic)
        ax.scatter(rho,i,s=75,color='#326b93')
        ax.text(min(1.02,rho+.015),i,f'{rho:.3f}',va='center',fontsize=9)
    ax.set_yticks(range(4),plot_names);ax.invert_yaxis()
    ax.set_xlim(0,1.12);ax.set_xlabel('Spearman agreement with Eq. (4) ranking (descriptive)')
    ax.set_title('Alternative DCNS formulations: ranking concordance')
    ax.grid(axis='x',alpha=.2);fig.tight_layout()
    fig.savefig(figs/'fig_noutate_alternative_formulations.png',dpi=300)
    fig.savefig(figs/'fig_noutate_alternative_formulations.pdf');plt.close(fig)
    # Compare Eq. (4) with individual components and equal-weight ablations.
    variants={
        'DCNS_original':raw,
        'NN_only':1-nns,
        'no_NN':score(nns,locs,base,novel,(0,0.5,0.5)),
        'density_only':np.clip(1-locs/base,0,1),
        'scaffold_only':novel.astype(float),
        'no_density':score(nns,locs,base,novel,(0.5,0,0.5)),
        'no_scaffold':score(nns,locs,base,novel,(0.5,0.5,0)),
        'nn_heavy':score(nns,locs,base,novel,(.60,.25,.15)),
        'density_heavy':score(nns,locs,base,novel,(.30,.55,.15)),
        'scaffold_heavy':score(nns,locs,base,novel,(.30,.25,.45)),
    }
    ab=[]
    for name,v in variants.items():
        rho=spearmanr(raw[:len(lit)],v[:len(lit)]).statistic
        ab.append({'variant':name,'spearman_with_original_literature':rho,
                   'median_AIM':float(np.median(v[[j for j,i in enumerate(all_idx) if i in lit and groups[i]=='AIM']])),
                   'median_CM':float(np.median(v[[j for j,i in enumerate(all_idx) if i in lit and groups[i]=='CM']]))})
    pd.DataFrame(ab).to_csv(out/'ablation_sensitivity.csv',index=False)
    aim=scored[scored.group=='AIM'].DCNS_original.to_numpy()
    cm=scored[scored.group=='CM'].DCNS_original.to_numpy()
    ci=boot_ci(aim,cm,rng,args.n_boot)
    p=perm_p(aim,cm,rng,args.n_perm)
    stats={'n_AIM':len(aim),'n_CM':len(cm),'n_reference_calibration':len(cal),
           'median_AIM':float(np.median(aim)),'median_CM':float(np.median(cm)),
           'median_difference_AIM_minus_CM':float(np.median(aim)-np.median(cm)),
           'bootstrap_95CI_median_difference':ci.tolist(),
           'permutation_p_two_sided_median_difference':float(p),
           'mann_whitney_p_two_sided':float(mannwhitneyu(aim,cm).pvalue),
           'density_baseline':base,'weights':list(weights),'k':args.k,
           'calibration_note':'Reference empirical distribution; not a validated probability of molecular novelty',
           'reference_policy':'Literature vs approved+ChEMBL+DrugCentral; no ChEMBL vs DrugCentral comparisons',
           'novelty_core_source':str(core_path)}
    (out/'statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    # figures
    fig,ax=plt.subplots(figsize=(8,4.5))
    for g in ['CM','AIM']:
        v=scored.loc[scored.group==g,'DCNS_original']
        ax.hist(v,bins=np.linspace(0,1,21),density=True,alpha=.55,label=f'{g} (n={len(v)})',color=COLORS[g])
    ax.set(xlabel='DCNS (Eq. 4)',ylabel='Density',title='DCNS (Eq. 4): CM vs AIM')
    ax.legend(frameon=False); fig.tight_layout();fig.savefig(figs/'fig_dcns_AIM_CM.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for g in ['CM','AIM']:
        v=scored.loc[scored.group==g,'DCNS_reference_percentile']
        ax.hist(v,bins=np.linspace(0,100,21),density=True,alpha=.55,label=f'{g} (n={len(v)})',color=COLORS[g])
    ax.set(xlabel='Reference-calibrated DCNS percentile',ylabel='Density',title='Novelty relative to the reference calibration distribution')
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(figs/'fig_calibrated_percentiles.png',dpi=220);plt.close(fig)
    # noutate: distinguish ablation, single components and alternative weights.
    # Bootstrap uncertainty is for molecule resampling, not external validity.
    categories={
        'Single components':['NN_only','density_only','scaffold_only'],
        'Component ablation':['no_NN','no_density','no_scaffold'],
        'Alternative weights':['nn_heavy','density_heavy','scaffold_heavy']}
    ab_ci=[]
    n_lit=len(lit)
    for category,names in categories.items():
        for name in names:
            v=variants[name][:n_lit]
            rho=float(spearmanr(raw[:n_lit],v).statistic)
            bs=[]
            for _ in range(600):
                idx=rng.integers(0,n_lit,n_lit)
                if np.unique(raw[idx]).size>1 and np.unique(v[idx]).size>1:
                    bs.append(float(spearmanr(raw[idx],v[idx]).statistic))
            lo,hi=np.percentile(bs,[2.5,97.5]) if bs else (np.nan,np.nan)
            ab_ci.append({'category':category,'variant':name,'spearman_rho':rho,
                          'bootstrap_95CI_lower':lo,'bootstrap_95CI_upper':hi})
    pd.DataFrame(ab_ci).to_csv(out/'ablation_rank_bootstrap_CI.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4.6),sharex=True)
    for ax,(category,names) in zip(axes,categories.items()):
        sub=pd.DataFrame(ab_ci).set_index('variant').loc[names]
        y=np.arange(len(sub))
        rho=sub.spearman_rho.to_numpy()
        lower=sub.bootstrap_95CI_lower.to_numpy();upper=sub.bootstrap_95CI_upper.to_numpy()
        valid=np.isfinite(lower)&np.isfinite(upper)
        ax.errorbar(rho[valid],y[valid],xerr=np.vstack([np.maximum(0,rho[valid]-lower[valid]),
                    np.maximum(0,upper[valid]-rho[valid])]),fmt='o',color='#315f86',capsize=3)
        ax.set_yticks(y,sub.index.str.replace('_',' ',regex=False))
        ax.invert_yaxis();ax.axvline(1,color='#888888',ls=':',lw=1)
        ax.set_title(category,fontsize=11);ax.set_xlim(0,1.03)
        ax.grid(axis='x',alpha=.15)
    fig.supxlabel('Spearman rank agreement with DCNS (Eq. 4) (95% bootstrap CI)')
    fig.suptitle('DCNS ranking robustness: component removal and weight perturbations',fontsize=13)
    fig.tight_layout();fig.savefig(figs/'fig_dcns_ablation.png',dpi=300)
    fig.savefig(figs/'fig_dcns_ablation.pdf');plt.close(fig)
    print('Done:',out)
    print('AIM',len(aim),'CM',len(cm),'reference calibration',len(cal),'median difference',stats['median_difference_AIM_minus_CM'])


