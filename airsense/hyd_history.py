"""Download public OpenCity station AQI tables and fit chronological direct-index models.
AQI tables are already reported indexes, NOT PM2.5 concentration measurements.
"""
import argparse, calendar, json, os, re
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
DATA=Path(os.getenv('AIRSENSE_HYD_DATA','data/hyderabad'))
CATALOG='https://data.opencity.in/api/3/action/package_show?id=hyderabad-hourly-air-quality-reports'
SOURCE='https://data.opencity.in/dataset/hyderabad-hourly-air-quality-reports'
HORIZONS=[1,6,12,24,48]

def fetch(url):
    import ssl,certifi
    with urlopen(Request(url,headers={'User-Agent':'AirSense-AI academic project/4.0','Accept':'text/csv,application/json,*/*'}),timeout=20,context=ssl.create_default_context(cafile=os.getenv('SSL_CERT_FILE') or certifi.where())) as r:
        return r.read(15_000_001)

def download(out=DATA, previous=None):
    """Reuse known Hyderabad raw tables; never search for or import unrelated datasets."""
    from .hyd_sources import RESOURCES
    from concurrent.futures import ThreadPoolExecutor
    out=Path(out);raw=out/'raw';raw.mkdir(parents=True,exist_ok=True)
    previous=Path(previous) if previous else Path.home()/'Downloads'/'airsense-ai-v3'/'data'/'hyderabad'
    def one(r):
        p=raw/r['path'];old=previous/'raw'/r['path'];errors=[]
        for candidate in (p,old):
            if candidate.is_file():
                try:
                    parse_wide(candidate,r['station']);p.write_bytes(candidate.read_bytes());print('Reused',r['station'],flush=True);return r,None
                except (ValueError,OSError) as e:errors.append(str(e))
        # Public direct download URL and the documented CKAN datastore CSV export.
        urls=[r['source'],r['source'].replace('newdata.opencity.in','data.opencity.in'), 'https://data.opencity.in/datastore/dump/'+r['id']]
        tmp=p.with_suffix('.part')
        for url in urls:
            try:
                b=fetch(url)
                if len(b)>15_000_000 or b.lstrip().startswith(b'<'):raise ValueError('Invalid CSV response')
                tmp.write_bytes(b);parse_wide(tmp,r['station']);tmp.replace(p);print('Downloaded',r['station'],flush=True);return {**r,'source':url},None
            except Exception as e:errors.append(str(e));tmp.unlink(missing_ok=True)
        print('Unavailable:',r['station'],flush=True);return None,{'station':r['station'],'errors':errors}
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(one,RESOURCES))
    resources=[r for r,e in results if r];failures=[e for r,e in results if e]
    (out/'download_status.json').write_text(json.dumps({'available':len(resources),'expected':len(RESOURCES),'failures':failures},indent=2))
    if not resources:raise ValueError('No Hyderabad station CSV could be retrieved. See data/hyderabad/download_status.json. No substitute dataset was used.')
    (out/'sources.json').write_text(json.dumps(resources,indent=2));return resources

def parse_month(s):
    s=str(s).strip()
    for pattern in ('%B-%Y','%b-%Y','%B %Y','%b %Y','%m-%Y','%B-%y'):
        try:return pd.to_datetime(s,format=pattern)
        except (ValueError,TypeError):pass
    return None

def normalize(d):
    required={'station','timestamp','aqi'}
    if not required.issubset(d):raise ValueError('Historical AQI CSV needs station,timestamp,aqi; timestamp must include offset or be India local time')
    d=d[list(required)].copy();d=d[d.station.notna()];d['station']=d.station.astype(str).str.strip()
    def timestamp(x):
        try:
            t=pd.Timestamp(x);return t.tz_localize('Asia/Kolkata').tz_convert('UTC') if t.tzinfo is None else t.tz_convert('UTC')
        except (ValueError,TypeError):return pd.NaT
    d['timestamp']=pd.to_datetime(d.timestamp.map(timestamp),utc=True);d['aqi']=pd.to_numeric(d.aqi,errors='coerce');d=d[d.timestamp.notna()&d.station.ne('')&d.aqi.between(0,500)&d.timestamp.dt.minute.eq(30)&d.timestamp.dt.second.eq(0)] # India local hourly grid -> UTC :30
    # Exact duplicate observations may be discarded, conflicting station-hours are withheld.
    d=d.drop_duplicates();d=d[~d.duplicated(['station','timestamp'],keep=False)]
    if d.empty:raise ValueError('No valid hourly AQI values. Verify file schema, local time and units.')
    return d.sort_values(['station','timestamp']).reset_index(drop=True)

def parse_wide(path,station):
    # CKAN dictionary shows month-year first column plus 00:00:00 through 23:00:00.
    # Headerless read preserves month markers even when stored as column labels.
    raw=pd.read_csv(path,header=None,dtype=str,encoding='utf-8-sig',keep_default_na=False)
    if raw.shape[1]>=26 and str(raw.iloc[0,0]).strip()=='_id':raw=raw.iloc[:,1:]
    if raw.shape[1]<25:raise ValueError(f'{path}: expected day/month plus 24 hourly columns; export normalized CSV instead')
    month=None;rows=[]
    for line in raw.itertuples(index=False,name=None):
        label=str(line[0]).strip();m=parse_month(label)
        if m is not None:month=m;continue
        day=None
        if re.fullmatch(r'\d{1,2}(?:\.0)?',label) and month is not None:
            n=int(float(label));
            if 1<=n<=calendar.monthrange(month.year,month.month)[1]:day=month.replace(day=n)
        elif re.search(r'\d{4}',label):
            try:day=pd.to_datetime(label,dayfirst=True).normalize()
            except (ValueError,TypeError):pass
        if day is None:continue
        for hour,v in enumerate(line[1:25]):rows.append({'station':station,'timestamp':day+pd.Timedelta(hours=hour),'aqi':v})
    if not rows:raise ValueError(f'{path}: no recognizable dates. Inspect source and convert to station,timestamp,aqi manually.')
    return normalize(pd.DataFrame(rows))

def prepare(out=DATA,manual=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if manual:d=normalize(pd.read_csv(manual))
    else:
        resources=json.loads((out/'sources.json').read_text());parts=[];errors=[]
        for r in resources:
            try:parts.append(parse_wide(out/'raw'/r['path'],r['station']))
            except ValueError as e:errors.append(str(e))
        if errors:print('\n'.join(errors),flush=True)
        if not parts:raise ValueError('No valid station tables; use --csv with normalized real observations')
        d=normalize(pd.concat(parts,ignore_index=True));(out/'import_warnings.json').write_text(json.dumps(errors))
    d.to_csv(out/'hourly_aqi.csv',index=False);print(f'{len(d):,} valid hourly index observations; {d.station.nunique()} stations',flush=True);return d

def feature_frame(d):
    parts=[]
    for s,g in d.groupby('station'):
        t=g.set_index('timestamp').aqi.sort_index();
        if (t.index.max()-t.index.min())>pd.Timedelta(days=3653):raise ValueError('Station time span exceeds ten years; inspect dates')
        idx=pd.date_range(t.index.min(),t.index.max(),freq='h');v=t.reindex(idx);x=pd.DataFrame({'station':s,'timestamp':idx,'current':v.values})
        for lag in [1,3,6,12,24,48,168]:x[f'lag{lag}']=v.shift(lag).values
        x['mean24']=v.rolling(24,min_periods=16).mean().values;x['mean168']=v.rolling(168,min_periods=100).mean().values
        local=idx.tz_convert('Asia/Kolkata');x['hour_sin']=np.sin(local.hour*2*np.pi/24);x['hour_cos']=np.cos(local.hour*2*np.pi/24);x['month_sin']=np.sin(local.month*2*np.pi/12);x['month_cos']=np.cos(local.month*2*np.pi/12);parts.append(x)
    return pd.concat(parts,ignore_index=True)
COLS=['current','lag1','lag3','lag6','lag12','lag24','lag48','lag168','mean24','mean168','hour_sin','hour_cos','month_sin','month_cos']
def train(out=DATA,max_train=20000):
    out=Path(out);d=normalize(pd.read_csv(out/'hourly_aqi.csv'));f=feature_frame(d);metrics=[];preds=[]
    if f.timestamp.nunique()<200:raise ValueError('At least 200 hourly slots required for chronological evaluation')
    unique=sorted(f.timestamp.unique());v=unique[int(.55*len(unique))];c=unique[int(.70*len(unique))];te=unique[int(.85*len(unique))]
    for h in HORIZONS:
        print(f'Training local AQI model: +{h}h',flush=True);y=f.groupby('station').current.shift(-h);ok=f.current.notna()&y.notna();end=f.timestamp+pd.Timedelta(hours=h);masks=[end<v,(f.timestamp>=v)&(end<c),(f.timestamp>=c)&(end<te),f.timestamp>=te];tr,va,ca,ts=[f.loc[ok&m] for m in masks]
        if min(map(len,(tr,va,ca,ts)))<20:raise ValueError('Not enough chronologically separated data')
        if len(tr)>max_train:tr=tr.sample(max_train,random_state=42)
        med=tr[COLS].median().fillna(0);enc=lambda z:z[COLS].fillna(med);rf=RandomForestRegressor(n_estimators=40,max_depth=12,min_samples_leaf=5,n_jobs=2,random_state=42).fit(enc(tr),y.loc[tr.index]);
        def individual(z):return np.column_stack([z.current,rf.predict(enc(z))]).clip(0,500)
        err=np.mean(abs(individual(va)-y.loc[va.index].to_numpy()[:,None]),axis=0);w=1/np.maximum(err,.01);w=w/w.sum();res=abs(individual(ca)@w-y.loc[ca.index]);n=len(res);rank=min(n,int(np.ceil((n+1)*.9)));radius=float(np.sort(res)[rank-1]);p=individual(ts);pred=p@w;actual=y.loc[ts.index].to_numpy();lo=np.maximum(0,pred-radius);hi=np.minimum(500,pred+radius)
        for name,z in [('persistence',p[:,0]),('random_forest',p[:,1]),('validation_weighted',pred)]:metrics.append({'horizon':h,'model':name,'mae':mean_absolute_error(actual,z),'rmse':float(np.sqrt(mean_squared_error(actual,z))),'r2':r2_score(actual,z),'n':len(actual),'coverage':float(((actual>=lo)&(actual<=hi)).mean()) if name=='validation_weighted' else None})
        q=ts[['station','timestamp']].copy();q['horizon']=h;q['actual']=actual;q['predicted']=pred;q['lower']=lo;q['upper']=hi;preds.append(q);joblib.dump({'model':rf,'median':med,'weights':w,'radius':radius,'horizon':h},out/f'aqi_{h}.joblib')
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False);pd.concat(preds).to_csv(out/'predictions.csv',index=False);print('Local historical training complete',flush=True)

def archive_analysis(out=None):
    out=Path(out or DATA);p=out/'hourly_aqi.csv'
    if not p.exists():raise ValueError('No Hyderabad archive available. Run the automatic setup script.')
    d=normalize(pd.read_csv(p));local=d.timestamp.dt.tz_convert('Asia/Kolkata');d['hour']=local.dt.hour;d['month']=local.dt.month
    stations=[]
    for n,g in d.groupby('station'):
        slots=int((g.timestamp.max()-g.timestamp.min()).total_seconds()/3600)+1
        stations.append({'station':n,'count':len(g),'mean':round(float(g.aqi.mean()),2),'median':round(float(g.aqi.median()),2),'p90':round(float(g.aqi.quantile(.9)),2),'coverage':round(len(g)/slots,3),'first':g.timestamp.min().isoformat(),'last':g.timestamp.max().isoformat()})
    def group(key):return [{'period':int(k),'mean':round(float(g.aqi.mean()),2),'count':len(g)} for k,g in d.groupby(key)]
    return {'kind':'historical_reported_aqi','source':SOURCE,'rows':len(d),'stations':stations,'hourly':group('hour'),'monthly':group('month'),'note':'Archived reported AQI, not current pollution. Stations have different observation periods and missingness; means are descriptive, not a current cleaner-area ranking.'}

def historical_summary():
    p=DATA/'hourly_aqi.csv';result={'available':p.exists(),'models':[h for h in HORIZONS if (DATA/f'aqi_{h}.joblib').exists()],'source':SOURCE}
    if p.exists():
        d=pd.read_csv(p,usecols=['station','timestamp']);result.update(rows=len(d),stations=sorted(d.station.unique()),first=d.timestamp.min(),last=d.timestamp.max())
    return result

def replay(station,horizon):
    p=DATA/'hourly_aqi.csv';m=DATA/f'aqi_{horizon}.joblib'
    if not p.exists() or not m.exists():raise ValueError('Run python -m airsense.hyd_history download, prepare and train first. No Hyderabad model supplied.')
    d=normalize(pd.read_csv(p));station=station or d.station.iloc[0];g=d[d.station==station]
    if g.empty:raise ValueError('Choose a station from the archived dataset')
    f=feature_frame(g);f=f[f.current.notna()];r=f.iloc[[-1]];a=joblib.load(m);pred=float(np.array([r.current.iloc[0],a['model'].predict(r[COLS].fillna(a['median']))[0]])@a['weights']);origin=r.timestamp.iloc[0];met=pd.read_csv(DATA/'metrics.csv');return {'station':station,'kind':'historical_replay','source':SOURCE,'origin':origin.isoformat(),'target':(origin+pd.Timedelta(hours=horizon)).isoformat(),'prediction':pred,'lower':max(0,pred-a['radius']),'upper':min(500,pred+a['radius']),'history':json.loads(g.tail(168).to_json(orient='records',date_format='iso')),'metrics':json.loads(met.to_json(orient='records')),'note':'Archived direct AQI index model (RF + persistence, validation-weighted); not a current prediction or pollutant concentration. Fresh compatible observations and validation required for operational use.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['download','prepare','train']);p.add_argument('--csv');p.add_argument('--max-train',type=int,default=20000);a=p.parse_args();{'download':lambda:download(),'prepare':lambda:prepare(manual=a.csv),'train':lambda:train(max_train=a.max_train)}[a.action]()

# Current direct-index inference is deliberately restricted to fresh, compatible user-supplied observations.
def current_forecast(frame,horizon,now=None):
    from datetime import datetime,timezone
    p=DATA/'hourly_aqi.csv';m=DATA/f'aqi_{horizon}.joblib'
    if not p.exists() or not m.exists():raise ValueError('Train Hyderabad historical AQI models first')
    d=normalize(frame);known=set(pd.read_csv(p,usecols=['station']).station.unique());unknown=set(d.station)-known
    if unknown:raise ValueError('Unknown stations: '+', '.join(sorted(unknown)[:10])+'; use matching verified historical station IDs')
    now=pd.Timestamp(now or datetime.now(timezone.utc));origin=d.timestamp.max()
    if origin>now or now-origin>pd.Timedelta(hours=2):raise ValueError('Latest observation must be within the preceding two hours; stale or future inputs rejected')
    if d.timestamp.min()<origin-pd.Timedelta(days=8):d=d[d.timestamp>=origin-pd.Timedelta(days=8)]
    f=feature_frame(d);a=joblib.load(m);result=[]
    for s,g in f.groupby('station'):
        r=g[g.timestamp==origin]
        if r.empty or pd.isna(r.current.iloc[0]) or pd.isna(r.mean24.iloc[0]) or len(g)<24:continue
        pred=float(np.array([r.current.iloc[0],a['model'].predict(r[COLS].fillna(a['median']))[0]])@a['weights']);result.append({'station':s,'observed_aqi':float(r.current.iloc[0]),'prediction':pred,'lower':max(0,pred-a['radius']),'upper':min(500,pred+a['radius'])})
    if not result:raise ValueError('No matching station has a fresh current reading and at least 16 valid hourly observations in the preceding 24 hours')
    return {'kind':'local_model_user_observations','origin':origin.isoformat(),'target':(origin+pd.Timedelta(hours=horizon)).isoformat(),'rows':sorted(result,key=lambda x:x['prediction']),'note':'Local historical AQI model using recent user-supplied reported AQI; verify source and station IDs. Historical calibration may not transfer to current conditions. No street-level claim or medical safety guarantee.'}

if __name__=='__main__':
    try:main()
    except (ValueError,OSError) as e:raise SystemExit(str(e)) from None
