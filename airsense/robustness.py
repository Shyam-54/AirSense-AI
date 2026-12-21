"""Forecast robustness ablation with matched masked test origins. PM2.5 only."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor
from .core import normalize,features,split_masks,score,weights_from_errors,calibrate
from .advanced import COLS,SEQ,prepare,array,regime,blend,predict_all
from .recovery import recovery_features,matrix as rec_matrix,COLS as REC_COLS
from .environment import interpolate

def build(d,method,virtual_model=None,coords=None):
    raw=normalize(d);f=features(raw,'forward' if method=='forward' else 'neighbor')
    if method in ('learned','wind'):
        rf=recovery_features(raw);missing=raw.pm25.isna()&rf[['past','mean','neighbor']].notna().any(axis=1)
        restored=raw.copy()
        if missing.any():restored.loc[missing,'pm25']=np.maximum(0,virtual_model['model'].predict(rec_matrix(rf[missing],virtual_model)))
        f=features(restored);original=features(raw);f['availability']=original.availability;f['estimated']=raw.pm25.isna()&f.current.notna();f['pm25']=raw.pm25
    if method=='wind':
        if not coords:raise ValueError('Coordinates required for wind-aware ablation')
        # Only simultaneous physical readings, never future or filled readings.
        f['wind_neighbor']=np.nan
        for _,g in raw.groupby('timestamp'):
            ss=[{'station':r.station,'lat':coords[r.station][0],'lon':coords[r.station][1],'pm25':r.pm25} for r in g.itertuples() if r.station in coords and pd.notna(r.pm25)]
            for i,r in g.iterrows():
                if r.station not in coords:continue
                e=interpolate(*coords[r.station],ss,r.wind_direction if pd.notna(r.wind_direction) else None,exclude=r.station)
                if e:f.loc[i,'wind_neighbor']=e['estimate']
        f['neighbor']=f.wind_neighbor.fillna(f.neighbor)
    for i in range(23,-1,-1):f[f'seq_{i}']=f.groupby('station').current.shift(i)
    return f

def run(frame,out,coords=None,horizon=6,seed=42,percentages=(0,10,20,30,50)):
    """Five ablations. Train only before first split; validate ensemble weights separately."""
    d=normalize(frame);truth=d.groupby('station').pm25.shift(-horizon);tr,va,ca,te=split_masks(d,horizon)
    rec=recovery_features(d);mask=tr&d.pm25.notna();v={'median':rec.loc[mask,REC_COLS].median()};v['model']=RandomForestRegressor(n_estimators=40,min_samples_leaf=5,n_jobs=2,random_state=seed).fit(rec_matrix(rec[mask],v),d.loc[mask,'pm25'])
    variants=[('conventional','forward',False),('virtual_recovery','learned',False),('adaptive_ensemble','learned',True)]
    if coords:variants.extend([('wind_aware','wind',False),('complete','wind',True)])
    trained={}
    for name,method,adaptive in variants:
        f=build(d,method,v,coords);good=f.current.notna()&truth.notna();train=f[tr&good];valid=f[va&good];a={'names':['persistence','random_forest'],'models':{},'median':train[COLS].median(),'volatility':float(train.std_24.median()),'wind_threshold':float(train.wind_speed.median())}
        a['models']['random_forest']=RandomForestRegressor(n_estimators=40,min_samples_leaf=5,max_depth=14,n_jobs=2,random_state=seed).fit(array(train,a),truth[train.index]);p=predict_all(valid,a);y=truth[valid.index].to_numpy();a['weights']={'global':weights_from_errors(y,p)}
        for r in np.unique(regime(valid,a)):
            m=regime(valid,a)==r
            if m.sum()>=30:a['weights'][r]=weights_from_errors(y[m],p[m])
        trained[name]=(method,adaptive,a)
    rng=np.random.default_rng(seed);res=[];test_start=d.loc[te,'timestamp'].min();ts=sorted(d.loc[d.timestamp>=test_start,'timestamp'].unique());eligible=d.timestamp.ge(test_start)&d.pm25.notna();target=te&truth.notna()
    for mode in ('random','outage'):
        for pct in percentages:
            corrupt=d.copy();hidden=pd.Series(False,index=d.index)
            for _,g in d[eligible].groupby('station'):
                if mode=='random':ids=rng.choice(g.index,round(len(g)*pct/100),replace=False)
                else:
                    n=round(len(ts)*pct/100);start=int(rng.integers(0,len(ts)-n+1));ids=g.index[g.timestamp.isin(ts[start:start+n])]
                hidden.loc[ids]=True
            corrupt.loc[hidden,'pm25']=np.nan;predictions={}
            for name,(method,adaptive,a) in trained.items():
                f=build(corrupt,method,v,coords);usable=f[target&f.current.notna()];p=predict_all(usable,a);z=blend(usable,p,a)[0] if adaptive else p[:,1];predictions[name]=pd.Series(z,index=usable.index)
            common=target.copy()
            for p in predictions.values():common&=d.index.isin(p.index)
            for name,p in predictions.items():
                rec={'model':name,'mode':mode,'missing_percent':pct,'actual_masked':int(hidden.sum()),'horizon':horizon,'seed':seed,'eligible_origins':int(target.sum()),'available_predictions':len(p),'matched_origins':int(common.sum())}
                if common.any():rec.update(score(truth[common],p.loc[d.index[common]]))
                res.append(rec)
    Path(out).parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(res).to_csv(out,index=False);return res
