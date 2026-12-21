"""Standalone hourly PM2.5 research pipeline. All feature construction is causal."""
from pathlib import Path
import json, math, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

HORIZONS = (6, 12, 24, 48)
WEATHER = ['temperature','humidity','wind_speed','wind_sin','wind_cos','rainfall']
FEATURES = ['current','lag_1','lag_6','lag_24','mean_6','std_24','availability','neighbor','hour_sin','hour_cos','year_sin','year_cos',*WEATHER]
MODELS = ('persistence','random_forest')
SEED = 42

def normalize(frame):
    required = {'timestamp','station','pm25'}
    if not required.issubset(frame): raise ValueError(f'Missing columns: {required-set(frame.columns)}')
    d = frame.copy()
    d['timestamp'] = pd.to_datetime(d.timestamp, utc=True, errors='raise')
    if not d.timestamp.eq(d.timestamp.dt.floor('h')).all(): raise ValueError('Hourly timestamps required')
    if d.station.isna().any(): raise ValueError('Missing station identifier')
    d['station'] = d.station.astype(str)
    if d.duplicated(['station','timestamp']).any(): raise ValueError('Duplicate station-hour rows; resolve conflicting records first')
    for c in ['pm25',*WEATHER,'wind_direction']:
        if c not in d: d[c] = np.nan
        d[c] = pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    d.loc[d.pm25<0,'pm25'] = np.nan
    d.loc[~d.humidity.between(0,100),'humidity'] = np.nan
    d.loc[d.wind_speed<0,'wind_speed'] = np.nan
    d.loc[d.rainfall<0,'rainfall'] = np.nan
    direction = np.deg2rad(d.wind_direction.where(d.wind_direction.between(0,360)))
    d['wind_sin'] = np.sin(direction).combine_first(d.wind_sin)
    d['wind_cos'] = np.cos(direction).combine_first(d.wind_cos)
    times = pd.date_range(d.timestamp.min(),d.timestamp.max(),freq='h')
    if len(times)*d.station.nunique()>2_000_000: raise ValueError('Input exceeds 2 million station-hours')
    idx = pd.MultiIndex.from_product([sorted(d.station.unique()),times],names=['station','timestamp'])
    return d.set_index(['station','timestamp']).reindex(idx).reset_index()

def features(d, recovery='neighbor'):
    """d is normalized; recovered observations are not used as ground truth."""
    d = d.copy().sort_values(['station','timestamp']).reset_index(drop=True)
    raw = d.pm25
    g = d.groupby('station',sort=False)
    recent = g.pm25.ffill(limit=6)
    past = g.pm25.transform(lambda x: x.shift(1).expanding(min_periods=24).mean())
    count = d.groupby('timestamp').pm25.transform('count') - raw.notna().astype(int)
    total = d.groupby('timestamp').pm25.transform('sum') - raw.fillna(0)
    neighbor = total.div(count.where(count>0))
    if recovery=='forward': recovered = raw.fillna(recent)
    elif recovery=='historical': recovered = raw.fillna(past)
    elif recovery=='neighbor': recovered = raw.fillna(neighbor).fillna(recent).fillna(past)
    else: raise ValueError('Unknown recovery method')
    d['current']=recovered
    d['estimated']=raw.isna() & recovered.notna()
    d['neighbor']=neighbor.fillna(recovered)
    d['availability']=raw.notna().astype(float).groupby(d.station).transform(lambda x:x.rolling(24,min_periods=1).mean())
    gg=d.groupby('station').current
    for n in [1,6,24]: d[f'lag_{n}']=gg.shift(n)
    d['mean_6']=gg.transform(lambda x:x.rolling(6,min_periods=3).mean())
    d['std_24']=gg.transform(lambda x:x.rolling(24,min_periods=6).std())
    hr=d.timestamp.dt.hour*2*np.pi/24
    yr=d.timestamp.dt.dayofyear*2*np.pi/365.25
    d['hour_sin'],d['hour_cos']=np.sin(hr),np.cos(hr)
    d['year_sin'],d['year_cos']=np.sin(yr),np.cos(yr)
    return d

def split_masks(d,h):
    ts = pd.DatetimeIndex(d.timestamp.unique()).sort_values()
    if len(ts)<400: raise ValueError('At least 400 hourly timestamps required; longer datasets recommended')
    a,b,c = [ts[int(len(ts)*p)] for p in (.55,.70,.85)]
    t=d.timestamp; target=t+pd.Timedelta(hours=h)
    return [(target<a),(t>=a)&(target<b),(t>=b)&(target<c),(t>=c)&(target<=ts[-1])]

def matrix(d, medians):
    return d[FEATURES].fillna(medians).fillna(0).to_numpy(dtype=float)

def predict_models(d, artifact):
    x=matrix(d,artifact['medians'])
    # Persistence requires an observed or explicitly recovered current concentration.
    return np.column_stack([d.current.to_numpy(), artifact['rf'].predict(x)])

def regimes(d, threshold):
    return np.where(d.availability<.9,'degraded',np.where(d.std_24.fillna(0)>threshold,'volatile','normal'))

def weights_from_errors(y,p):
    errors=np.mean(np.abs(p-y[:,None]),axis=0)
    w=1/np.maximum(errors,1e-6)
    return w/w.sum()

def adaptive(d,p,artifact):
    r=regimes(d,artifact['volatility_threshold'])
    w=np.array([artifact['weights'].get(i,artifact['weights']['global']) for i in r])
    return np.sum(w*p,axis=1), w

def score(y,p):
    return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))), 'r2':float(r2_score(y,p)) if len(y)>1 else None,'n':len(y)}

def calibrate(residuals, alpha=.1):
    n=len(residuals); k=math.ceil((n+1)*(1-alpha))
    if k>n: raise ValueError('Insufficient calibration samples')
    return float(np.sort(residuals)[k-1])

def train(frame, out, horizons=HORIZONS, seed=SEED):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    d=features(normalize(frame)); records=[]; predictions=[]
    for h in horizons:
        if h not in HORIZONS: raise ValueError('Unsupported horizon')
        y=d.groupby('station').pm25.shift(-h)
        good=y.notna()&d.current.notna()
        tr,va,ca,te=[d.loc[m&good].copy() for m in split_masks(d,h)]
        if min(map(len,[tr,va,ca,te]))<20: raise ValueError(f'Insufficient usable data for {h}h split')
        med=tr[FEATURES].median(); rf=RandomForestRegressor(n_estimators=60,max_depth=16,min_samples_leaf=5,n_jobs=2,random_state=seed)
        rf.fit(matrix(tr,med),y.loc[tr.index]); threshold=float(tr.std_24.median())
        if not np.isfinite(threshold): threshold=0.
        a={'rf':rf,'medians':med,'volatility_threshold':threshold,'horizon':h}
        p=predict_models(va,a); yy=y.loc[va.index].to_numpy(); r=regimes(va,threshold)
        a['weights']={'global':weights_from_errors(yy,p)}
        for group in ['degraded','volatile','normal']:
            m=r==group
            if m.sum()>=30: a['weights'][group]=weights_from_errors(yy[m],p[m])
        cp,_=adaptive(ca,predict_models(ca,a),a); a['radius']=calibrate(np.abs(y.loc[ca.index].to_numpy()-cp))
        started=time.perf_counter(); p=predict_models(te,a); ap,w=adaptive(te,p,a); elapsed=time.perf_counter()-started
        yy=y.loc[te.index].to_numpy(); lower=np.maximum(0,ap-a['radius']); upper=ap+a['radius']
        for name,pred in [('persistence',p[:,0]),('random_forest',p[:,1]),('fixed_equal_ensemble',p.mean(axis=1)),('adaptive_ensemble',ap)]:
            result={'horizon_hours':h,'model':name,**score(yy,pred)}
            if name=='adaptive_ensemble': result.update(interval_coverage=float(np.mean((yy>=lower)&(yy<=upper))),interval_mean_width=float(np.mean(upper-lower)),batch_inference_ms=elapsed*1000)
            records.append(result)
        result=te[['station','timestamp','estimated','availability']].copy(); result['target_timestamp']=result.timestamp+pd.Timedelta(hours=h); result['horizon_hours']=h; result['actual_pm25']=yy; result['predicted_pm25']=ap; result['lower']=lower; result['upper']=upper; result['persistence_weight']=w[:,0]; result['random_forest_weight']=w[:,1]; predictions.append(result)
        joblib.dump(a,out/f'model_{h}.joblib')
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False)
    pd.concat(predictions).to_csv(out/'predictions.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'seed':seed,'horizons':list(horizons),'target':'hourly PM2.5 (µg/m³)','split':'55/15/15/15 chronological with horizon purging','interval_nominal_coverage':.9,'source_kind':'user_supplied_historical_data','first_timestamp':str(d.timestamp.min()),'last_timestamp':str(d.timestamp.max()),'stations':int(d.station.nunique())},indent=2))
    return records

def forecast(frame,artifact):
    d=features(normalize(frame))
    if d.timestamp.nunique()<25: raise ValueError('At least 25 consecutive hourly slots of history required')
    latest=d[d.timestamp==d.timestamp.max()].copy()
    latest=latest[latest.current.notna()]
    if latest.empty: return []
    p=predict_models(latest,artifact); ap,w=adaptive(latest,p,artifact)
    rows=[]
    for i,(_,row) in enumerate(latest.iterrows()):
        rows.append({'station':row.station,'origin':row.timestamp.isoformat(),'target_timestamp':(row.timestamp+pd.Timedelta(hours=artifact['horizon'])).isoformat(),'pm25':float(ap[i]),'lower':float(max(0,ap[i]-artifact['radius'])),'upper':float(ap[i]+artifact['radius']),'current_estimated':bool(row.estimated),'availability_24h':float(row.availability),'weights':dict(zip(MODELS,map(float,w[i]))),'individual_predictions':dict(zip(MODELS,map(float,p[i]))),'regime':str(regimes(latest.iloc[[i]],artifact['volatility_threshold'])[0]),'kind':'model_prediction','warning':'Historical calibration does not guarantee coverage under distribution shift.'})
    return rows

def recovery_experiment(frame, percentages=(0,10,20,30,50), mode='random', seed=SEED):
    d=normalize(frame); times=pd.DatetimeIndex(d.timestamp.unique()).sort_values(); start=times[int(.85*len(times))]; eligible=d.timestamp.ge(start)&d.pm25.notna(); rng=np.random.default_rng(seed); results=[]
    for pct in percentages:
        mask=pd.Series(False,index=d.index)
        for station, group in d[eligible].groupby('station'):
            n=round(len(group)*pct/100)
            if mode=='random': chosen=rng.choice(group.index,n,replace=False)
            elif mode=='outage':
                # Select a contiguous wall-clock station outage, not scattered observations.
                test_times=times[times>=start]; duration=round(len(test_times)*pct/100)
                offset=int(rng.integers(0,len(test_times)-duration+1)) if duration else 0
                chosen=group.index[group.timestamp.isin(test_times[offset:offset+duration])]
            else: raise ValueError('mode must be random or outage')
            mask.loc[chosen]=True
        corrupted=d.copy(); corrupted.loc[mask,'pm25']=np.nan
        for method in ('forward','historical','neighbor'):
            recovered=features(corrupted,method).current; valid=mask & recovered.notna()
            results.append({'missing_percent_requested':pct,'mode':mode,'method':method,'masked':int(mask.sum()),'recovered':int(valid.sum()),'coverage':float(valid.sum()/mask.sum()) if mask.any() else None,'mae':float(mean_absolute_error(d.loc[valid,'pm25'],recovered[valid])) if valid.any() else None,'rmse':float(np.sqrt(mean_squared_error(d.loc[valid,'pm25'],recovered[valid]))) if valid.any() else None,'seed':seed})
    return results
