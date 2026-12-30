from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D
from checkpoint_data_reader import load_checkpoint
B=Path(__file__).resolve().parents[1]
import argparse
parser=argparse.ArgumentParser(description='Rebuild v16 S2, S5, S6 and S8 from saved author values; no model fitting.')
parser.add_argument('--data-dir',type=Path,default=B/'snapshots/ICHT_v16/data')
parser.add_argument('--out',type=Path,default=B/'reproduced_v16')
args=parser.parse_args()
R=args.data_dir.resolve();O=args.out.resolve();O.mkdir(parents=True,exist_ok=True)
F=O/'figures';F.mkdir(exist_ok=True);CHECKS=[];SOURCES={}
def load(rel):
 p=R/rel;SOURCES[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return pd.read_csv(p,keep_default_na=False)
def save(fig,name):
 fig.savefig(F/(name+'.png'),dpi=400,facecolor='white');fig.savefig(F/(name+'.pdf'),dpi=400,facecolor='white');plt.close(fig)
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
REPS=['ecfp4','rdkit_fp','maccs','morgan_count'];METHODS=['pca','tsne','umap','gtm'];KS=[2,5,10,20,50]
prot=load('results - step3/04 - preprocessing/protocols_summary.csv');names=list(dict.fromkeys(prot.protocol));codes={p:f'P{i+1:02d}' for i,p in enumerate(names)}
colors=plt.get_cmap('tab20').colors
for letter,rep in zip('ABCD',REPS):
 path=R/f'results - step3/10 - execution/checkpoints/{rep}/protocols_checkpoint.pkl';SOURCES[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
 _,(_,curves)=load_checkpoint(path);sub=prot[prot.representation==rep]
 fig,axs=plt.subplots(2,3,figsize=(7.2,5.7));fig.subplots_adjust(left=.085,right=.98,top=.9,bottom=.25,hspace=.58,wspace=.50)
 for ax,(metric,title) in zip(axs.flat,[('_lcmc','LCMC(k)'),('_qnn','Q_NN(k)'),('QNN','P_NN@k'),('T','Trustworthiness')]):
  for j,name in enumerate(names):
   row=sub[sub.protocol==name].iloc[0];v=curves[name][metric] if metric.startswith('_') else np.array([row[f'{metric}@{k}'] for k in KS],float)
   assert np.isfinite(v).all()
   x=np.arange(1,len(v)+1) if metric.startswith('_') else KS
   line,=ax.plot(x,v,color=colors[j],lw=.8,marker=None if metric.startswith('_') else 'o',ms=2)
   assert np.array_equal(line.get_ydata(),v);CHECKS.append(f'S5 {rep} {name} {metric}')
  if metric.startswith('_'):ax.set_xscale('log')
  else:ax.set_xticks(KS)
  ax.set_title(title);ax.set_xlabel('k');ax.tick_params(labelsize=7)
 for ax,(metric,title) in zip(axs.flat[4:],[('QNN@20','P_NN@20 ranking'),('AUC_RNX_logK','AUC R_NX ranking')]):
  ordered=sub.sort_values(metric);bars=ax.barh([codes[v] for v in ordered.protocol],ordered[metric],height=.75,color='#4b93b9')
  assert np.allclose([p.get_width() for p in bars],ordered[metric],rtol=0,atol=0);CHECKS.append(f'S5 {rep} ranking {metric}')
  ax.tick_params(labelsize=7);ax.set_title(title);ax.set_xlim(left=0)
 fig.suptitle(f'{letter}  {rep.replace("rdkit_fp","RDKit-FP").replace("morgan_count","Morgan counts").replace("ecfp4","ECFP4").replace("maccs","MACCS")}',x=.06,ha='left',fontweight='bold',fontsize=12)
 for j,name in enumerate(names):
  col=j%2;row=j//2;x=.08+col*.48;y=.19-row*.029
  fig.text(x,y,f'{codes[name]}  {name}',fontsize=7)
  fig.lines.append(Line2D([x-.025,x-.004],[y+.004,y+.004],transform=fig.transFigure,color=colors[j],lw=1.5))
 save(fig,'Figure_S05'+letter)
summary=load('results - step3/07 - benchmark/benchmark_summary_mean_sd.csv');summary=summary[summary.space=='norm']
metrics=[('QNN@20','P_NN@20'),('LCMC@20','LCMC@20'),('T@20','Trustworthiness@20'),('C@20','Continuity@20'),('AUC_RNX_logK','AUC R_NX (log k)'),('Qlocal','Qlocal (Orlov)'),('Qglobal','Qglobal (Orlov)')]
fig,axes=plt.subplots(2,4,figsize=(7.2,5.2));order=['ecfp4','maccs','morgan_count','rdkit_fp'];cc=['#438fc2','#ff8a24','#4bad4f','#db4046']
for ax,(metric,title) in zip(axes.flat,metrics):
 for i,rep in enumerate(order):
  g=summary[summary.representation==rep].set_index('method').loc[METHODS];v=g[metric+'_mean'].to_numpy(float);sd=g[metric+'_sd'].to_numpy(float)
  bars=ax.bar(np.arange(4)+(i-1.5)*.19,v,width=.19,yerr=sd,capsize=1,color=cc[i],label=rep)
  assert np.array_equal([p.get_height() for p in bars],v);CHECKS.append(f'S6 {metric} {rep}')
 ax.set_xticks(range(4),['PCA','t-SNE','UMAP','GTM'],rotation=40,ha='right');ax.set_title(title,fontsize=8);ax.set_ylim(bottom=0);ax.tick_params(labelsize=7)
axes.flat[-1].axis('off');axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc='center',fontsize=8,frameon=False)
fig.subplots_adjust(left=.065,right=.985,top=.9,bottom=.13,wspace=.72,hspace=.52)
fig.suptitle('L2-normalized space; mean ± sample SD across three seeds',fontsize=10)
save(fig,'Figure_S06')
data={rep:load(f'results - step3/06 - dimensionality reduction/{rep}/norm/coordinates.csv') for rep in REPS}
runs=load('results - step3/07 - benchmark/benchmark_runs_all.csv')
for panel in [0,1]:
 fig,axs=plt.subplots(4,4,figsize=(7.2,7.3));fig.subplots_adjust(left=.09,right=.89,top=.91,bottom=.07,wspace=.42,hspace=.52)
 for i,rep in enumerate(REPS):
  d=data[rep];assert len(d)==11722
  for j,method in enumerate(METHODS):
   ax=axs[i,j];x=d[method+'_1'].to_numpy(float);y=d[method+'_2'].to_numpy(float);v=d[method+'_PNN'].to_numpy(float)
   assert np.isfinite(np.column_stack([x,y,v])).all()
   expected=runs[(runs.representation==rep)&(runs.method==method)&(runs.space=='norm')&(runs.seed==42)].iloc[0]['QNN@20'];assert abs(v.mean()-expected)<1e-7
   if panel==0:
    ix=np.argsort(v);plot=ax.scatter(x[ix],y[ix],c=v[ix],s=.7,cmap='viridis',vmin=0,vmax=1,linewidths=0,rasterized=True)
    assert np.array_equal(np.asarray(plot.get_offsets()),np.column_stack([x[ix],y[ix]]))
   else:plot=ax.hexbin(x,y,C=v,reduce_C_function=np.mean,gridsize=35,cmap='viridis',vmin=0,vmax=1,mincnt=1)
   CHECKS.append(f'S8 {panel} {rep} {method}')
   if i==0:ax.set_title(method.upper(),fontsize=8)
   if j==0:ax.set_ylabel(rep,fontsize=8)
   ax.tick_params(labelsize=7);ax.locator_params(axis='both',nbins=3)
 cax=fig.add_axes([.92,.17,.018,.62]);fig.colorbar(plot,cax=cax,label='P_NN@20' if panel==0 else 'Mean P_NN@20')
 fig.suptitle('A  Per-molecule values' if panel==0 else 'B  Hexagonal-bin means',fontsize=12,fontweight='bold',x=.08,ha='left')
 save(fig,'Figure_S08'+('A' if panel==0 else 'B'))
# Re-draw the same ranked scaffold structures at a native higher resolution.
molecules=[];legends=[];selected=[]
for group in ['AIM','CM']:
 d=load(f'results - step2/02 - novelty/03 - rare scaffolds/rssds_{group}.csv').sort_values('RSSDS',ascending=False).head(8)
 assert len(d)==8
 for row in d.itertuples():
  mol=Chem.MolFromSmiles(row.scaffold);assert mol is not None
  molecules.append(mol);legends.append(f'{group}: RSSDS={row.RSSDS:.2f}  freq={row.freq_ref}')
  selected.append({'group':group,'scaffold':row.scaffold,'RSSDS':row.RSSDS,'freq_ref':row.freq_ref})
for svg in [False,True]:
 drawer=(rdMolDraw2D.MolDraw2DSVG if svg else rdMolDraw2D.MolDraw2DCairo)(3000,2600,750,650)
 opts=drawer.drawOptions();opts.fixedFontSize=34;opts.legendFontSize=32;opts.padding=.12
 drawer.DrawMolecules(molecules,legends=legends);drawer.FinishDrawing();drawing=drawer.GetDrawingText()
 p=F/('Figure_S02.svg' if svg else 'Figure_S02.png')
 p.write_text(drawing,encoding='utf-8') if svg else p.write_bytes(drawing)
(O/'S2_selected_scaffolds.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')

(O/'render_validation.json').write_text(json.dumps({'saved_value_checks_passed':CHECKS,'input_sha256':{str(Path(k).relative_to(R)):v for k,v in SOURCES.items()},'model_fitting_performed':False},indent=2),encoding='utf-8')
