"""Train-only virtual sensor learning, masked holdout comparison."""
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import RandomForestRegressor
from .core import normalize,features,score,calibrate
from .environment import interpolate

def recovery_features(d):
    d=d.copy();g=d.groupby('station').pm25;d['past']=g.transform(lambda x:x.shift(1).ffill(limit=24));d['mean']=g.transform(lambda x:x.shift(1).rolling(24,min_periods=3).mean());total=d.groupby('timestamp').pm25.transform('sum')-d.pm25.fillna(0);n=d.groupby('timestamp').pm25.transform('count')-d.pm25.notna().astype(int);d['neighbor']=total/n.where(n>0);d['hour']=d.timestamp.dt.hour;return d
COLS=['past','mean','neighbor','hour','temperature','humidity','wind_speed','wind_sin','wind_cos']
def matrix(d,a):return d[COLS].fillna(a['median']).fillna(0).to_numpy()
def train(frame,out,seed=42):
    d=normalize(frame);t=sorted(d.timestamp.unique());tr=d.timestamp<t[int(.7*len(t))];cal=(d.timestamp>=t[int(.7*len(t))])&(d.timestamp<t[int(.85*len(t))]);f=recovery_features(d);tr&=d.pm25.notna();cal&=d.pm25.notna();a={'median':f.loc[tr,COLS].median()};a['model']=RandomForestRegressor(n_estimators=60,min_samples_leaf=5,n_jobs=2,random_state=seed).fit(matrix(f[tr],a),d.loc[tr,'pm25']);a['radius']=calibrate(abs(d.loc[cal,'pm25'].to_numpy()-a['model'].predict(matrix(f[cal],a))));joblib.dump(a,out);return a

def recover(frame,a=None,method='learned',coordinates=None):
    d=normalize(frame);f=recovery_features(d);v=d.pm25.copy();missing=v.isna()
    if method in ('forward','historical','neighbor'):v=features(d,method).current
    elif method=='learned':
        if a is None:raise ValueError('Train virtual sensor estimator first')
        eligible=missing&f[['past','mean','neighbor']].notna().any(axis=1)
        if eligible.any():v.loc[eligible]=np.maximum(0,a['model'].predict(matrix(f[eligible],a)))
    elif method=='idw':
        if not coordinates:raise ValueError('Station coordinates required for IDW')
        for _,g in d.groupby('timestamp'):
            if not g.pm25.isna().any():continue
            stations=[{'station':r.station,'pm25':None if pd.isna(r.pm25) else r.pm25,'lat':coordinates[r.station][0],'lon':coordinates[r.station][1]} for r in g.itertuples() if r.station in coordinates]
            for idx,r in g[g.pm25.isna()].iterrows():
                if r.station not in coordinates:continue
                e=interpolate(*coordinates[r.station],stations,exclude=r.station)
                if e:v.loc[idx]=e['estimate']
    else:raise ValueError('Unsupported recovery method')
    d['recovered']=v;d['estimated']=missing&v.notna();return d

def benchmark(frame,a,coordinates=None,seed=42,percentages=(0,10,20,30,50),duration=None):
    d=normalize(frame);times=sorted(d.timestamp.unique());test=times[int(.85*len(times)):];rng=np.random.default_rng(seed);out=[]
    for mode in ('random','outage'):
        for pct in percentages:
            mask=pd.Series(False,index=d.index)
            for _,g in d[d.timestamp.isin(test)&d.pm25.notna()].groupby('station'):
                if mode=='random':ids=rng.choice(g.index,round(len(g)*pct/100),replace=False)
                else:
                    n=min(len(test),duration if duration is not None and pct>0 else round(len(test)*pct/100));start=int(rng.integers(0,len(test)-n+1));ids=g.index[g.timestamp.isin(test[start:start+n])]
                mask.loc[ids]=True
            bad=d.copy();bad.loc[mask,'pm25']=np.nan
            for method in ['forward','historical','neighbor','learned']+(['idw'] if coordinates else []):
                r=recover(bad,a,method,coordinates);ok=mask&r.recovered.notna();out.append({'mode':mode,'percent':pct,'outage_hours_override':duration if mode=='outage' and pct>0 else None,'method':method,'masked':int(mask.sum()),'recovered':int(ok.sum()),'coverage':float(ok.sum()/mask.sum()) if mask.any() else None,**(score(d.loc[ok,'pm25'],r.loc[ok,'recovered']) if ok.any() else {})})
    return out
