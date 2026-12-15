"""T4 real-data confirmation and q32 case-study figure (Amendment A-1)."""
from __future__ import annotations
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import active_predicates, tc
from dpg_mtl.models import fit_matched
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_native_fractional_sinks, extract_br_fractional_sinks

def holm(p):
    order=np.argsort(p); adjusted=np.empty(len(p)); running=0.
    for rank,i in enumerate(order):
        running=max(running,(len(p)-rank)*p[i]); adjusted[i]=min(1.,running)
    return adjusted

def main():
    out=Path('results'); figdir=Path('figures'); out.mkdir(exist_ok=True); figdir.mkdir(exist_ok=True)
    rows=[]; case_candidates=[]
    for name in ('emotions','scene','yeast'):
        ds=load_openml(name)
        for seed in range(10):
            Xtr,Ytr,Xv,Yv,Xte,Yte=split_60_20_20(ds.X,ds.Y,seed)
            native,br,params=fit_matched(Xtr,Ytr,Xv,Yv,seed)
            edges=quantile_edges(Xtr,32); nr=extract_native_fractional_sinks(native,'q32',edges); brx=extract_br_fractional_sinks(br,'q32',edges)
            native_f1=f1_score(Yte,native.predict(Xte),average='macro',zero_division=0); br_f1=f1_score(Yte,br.predict(Xte),average='macro',zero_division=0)
            values=[]
            for a,b in permutations(range(Ytr.shape[1]),2):
                n,bv=tc(nr.path_records,nr.gains,a,b),tc(brx.path_records,brx.gains,a,b); values.append(n-bv)
                rows.append({'dataset':name,'seed':seed,'source':a,'target':b,'tc_native':n,'tc_br':bv,'excess':n-bv,'native_macro_f1':native_f1,'br_macro_f1':br_f1,'br_parameters':repr(params)})
                if seed==0: case_candidates.append((n,name,a,b,ds,nr))
    frame=pd.DataFrame(rows); frame.to_csv(out/'t4_real.csv',index=False)
    pvals=[]; wil=[]
    for name,b in frame.groupby('dataset'):
        v=b.groupby('seed').excess.median().to_numpy(); stat,p=wilcoxon(v,alternative='greater')
        pvals.append(p); wil.append({'dataset':name,'median_excess':np.median(v),'wilcoxon_statistic':stat,'p_one_sided':p,'median_abs_f1_gap':np.median(np.abs(b.groupby('seed').native_macro_f1.first()-b.groupby('seed').br_macro_f1.first()))})
    for row,q in zip(wil,holm(np.array(pvals))): row['p_holm']=q
    pd.DataFrame(wil).to_csv(out/'t4_wilcoxon.csv',index=False)
    # Seed-0 highest-TC ordered pair; rank its shared predicates by target sink mass.
    _,name,a,b,ds,r=max(case_candidates,key=lambda x:x[0]); shared=active_predicates(r.gains[a]) & active_predicates(r.gains[b])
    masses={k:r.predicate_mass[b].get(k,0.) for k in shared}; top=sorted(masses,key=masses.get,reverse=True)[:10]
    total=sum(masses.values()) or 1.; conc=[]; cumulative=0.
    for i,k in enumerate(top,1): cumulative+=masses[k]; conc.append({'dataset':name,'seed':0,'source':a,'target':b,'k':i,'predicate':str(k),'cumulative_shared_mass':cumulative/total})
    pd.DataFrame(conc).to_csv(out/'t4_concentration.csv',index=False)
    G=nx.DiGraph(); labels={k:f'{ds.feature_names[k[0]]} {k[2]} {k[1]}' for k in top}
    for k in top:G.add_node(labels[k],kind='predicate',weight=masses[k])
    for rec in r.path_records:
        if rec['label']!=b: continue
        path=[labels[k] for k in rec['predicates'] if k in labels]
        for u,v in zip(path,path[1:]): G.add_edge(u,v,weight=G.get_edge_data(u,v,{}).get('weight',0)+rec['mass'])
    for sink in (f'S_{a}',f'S_{b}'):G.add_node(sink,kind='sink',weight=1)
    for k in top:
        G.add_edge(labels[k],f'S_{b}',weight=masses[k]); G.add_edge(labels[k],f'S_{a}',weight=r.predicate_mass[a].get(k,0.))
    pos=nx.spring_layout(G,seed=0); colors=['#cfe8f3' if G.nodes[n]['kind']=='predicate' else '#d9f0d3' for n in G]
    plt.figure(figsize=(11,7)); nx.draw(G,pos,with_labels=True,node_color=colors,node_size=1100,font_size=7,arrows=True,width=[max(.5,np.log1p(d['weight'])) for _,_,d in G.edges(data=True)])
    plt.tight_layout(); plt.savefig(figdir/'t4_case_study.svg'); plt.savefig(figdir/'t4_case_study.pdf'); plt.close()
if __name__=='__main__': main()
