"""A1 cutoff-sensitivity grid under q32."""
from __future__ import annotations
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.ensemble import RandomForestClassifier
from dpg_mtl.data import random_split_60_20_20
from dpg_mtl.generators import generate
from dpg_mtl.metrics import tc
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_native_fractional_sinks
def main():
 rows=[]
 for gen in ('G1','G2','G3','G4','G5'):
  for seed in range(10):
   X,Y=generate(gen,seed); Xtr,Ytr,_,_,_,_=random_split_60_20_20(X,Y,seed); m=RandomForestClassifier(n_estimators=200,random_state=seed,n_jobs=-1).fit(Xtr,Ytr)
   r=extract_native_fractional_sinks(m,'q32',quantile_edges(Xtr,32))
   for q,g in product((10,25,50),(.01,.05,.10)):
    rows.append({'generator':gen,'seed':seed,'top_q':q,'min_gain':g,'tc':tc(r.path_records,r.gains,0,1,q,g)})
 pd.DataFrame(rows).to_csv(Path('results')/'a1_cutoffs.csv',index=False)
if __name__=='__main__':main()
