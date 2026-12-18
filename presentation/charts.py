"""Plot the archived development and test results as presentation-size SVGs."""
from pathlib import Path
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

base=Path(__file__).resolve().parent
load=lambda name: json.loads((base.parent/'results'/(name+'.json')).read_text())
analysis=load('paper_analysis')
test=load('test_summary')
red='#b52c25'
ink='#1c1c1c'
gray='#555555'
mpl.rcParams.update({'font.size':14,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'text.color':ink,'xtick.color':gray,'ytick.color':gray,'svg.hashsalt':'Team10'})
def save(fig,name):
 fig.savefig(base/'assets'/(name+'.svg'),transparent=True,bbox_inches='tight',pad_inches=.08,metadata={'Date':None})
 plt.close(fig)
fig,ax=plt.subplots(figsize=(10.8,3.3))
x=np.array([250,750,2000,6000,30000])
y=[analysis['berturk_dev'][str(v)]['mean'] for v in x]
ax.set_xscale('log')
ax.set_xticks(x, ['250','750','2,000','6,000','30,000'])
ax.minorticks_off()
ax.set_xlim(190,44000)
ax.set_ylim(.65,.88)
ax.set_yticks([.65,.7,.75,.8,.85])
ax.grid(False)
ax.plot(x,y,color=ink,lw=3,marker='o',ms=9)
for i,(v,s) in enumerate(zip(x,y)):
 ax.annotate(f'{s:.3f}',(v,s),xytext=(-3 if i==0 else 0,19 if i==0 else (15 if i!=1 else -23)),textcoords='offset points',ha='center',fontweight='bold')
for model in ('qwen3-14b','gemma-4-12b'):
 ax.axhline(analysis['models'][model]['dev']['mean'],color=red,lw=1.5,ls='--')
ax.text(35000,.752,'LLM scores of 0.777 and 0.778',ha='right',va='top',color=red)
ax.text(255,.831,'BERTurk',fontweight='bold')
save(fig,'learning')
fig,ax=plt.subplots(figsize=(10.4,2.7))
ax.set_xlim(-.038,.072)
ax.set_ylim(-.65,1.8)
ax.set_yticks([1,0],['vs. Qwen3-8B','vs. Gemma-2-9B'])
ax.axvline(0,color=ink,lw=1.3)
ax.grid(False)
for i,m in enumerate(('gemma-2-9b','qwen3-8b')):
 c=test['comparisons']['berturk_750_vs_'+m+'_fewshot_v2']
 a,b=analysis['models'][m]['test']['two_level_ci']
 col=red if i else ink
 ax.plot([a,b],[i,i],lw=3,c=col,marker='|',ms=14,mew=2)
 ax.plot(c['gap'],i,'o',ms=10,c=col)
 ax.annotate(f"{c['gap']:+.3f}",(c['gap'],i),xytext=(0,16),textcoords='offset points',ha='center',color=col,fontweight='bold')
ax.set_xticks([-.02,0,.02,.04,.06],['−0.02','0','+0.02','+0.04','+0.06'])
save(fig,'intervals')
