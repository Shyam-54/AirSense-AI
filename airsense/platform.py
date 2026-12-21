"""Extended API routes for the local research platform."""
import os,json,io,time,threading
from pathlib import Path
from functools import lru_cache
import pandas as pd,numpy as np,joblib
from fastapi import APIRouter,HTTPException,Query
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field,ConfigDict
from . import advanced,environment as env,live,recovery
from .api import ROOT
router=APIRouter(prefix='/v2');STATIC=Path(__file__).parent/'static'
class Row(BaseModel):
    model_config=ConfigDict(extra='ignore',allow_inf_nan=False)
    station:str=Field(min_length=1,max_length=100);timestamp:str;pm25:float|None=None;pm10:float|None=None;so2:float|None=None;no2:float|None=None;co:float|None=None;o3:float|None=None;nh3:float|None=None;pb:float|None=None;temperature:float|None=None;humidity:float|None=None;wind_speed:float|None=None;wind_direction:float|None=None;rainfall:float|None=None
class Station(BaseModel):
    model_config=ConfigDict(allow_inf_nan=False)
    station:str;lat:float=Field(ge=-90,le=90);lon:float=Field(ge=-180,le=180);pm25:float|None=Field(default=None,ge=0)
class History(BaseModel):
    rows:list[Row]=Field(min_length=1,max_length=30000)
    pollutant:str='pm25';horizon:int=Field(default=6,ge=1,le=48)
class Scenario(History):
    changes:dict[str,float]=Field(default_factory=dict,max_length=8)
    outage_stations:list[str]=Field(default_factory=list,max_length=100)
class Spatial(BaseModel):
    stations:list[Station]=Field(min_length=1,max_length=300);wind_speed:float=Field(default=0,ge=0,le=50);wind_direction:float=Field(default=0,ge=0,le=360);horizon:int=Field(default=6,ge=1,le=48);failed:list[str]=Field(default_factory=list,max_length=100)
class Route(Spatial):
    start:tuple[float,float];end:tuple[float,float];mode:str='driving'
class Experiment(History):
    seed:int=42;duration:int|None=Field(default=None,ge=1,le=500);coordinates:dict[str,tuple[float,float]]|None=None
class AlertRequest(BaseModel):
    aqi:list[dict]=Field(default_factory=list,max_length=300);predictions:list[dict]=Field(default_factory=list,max_length=300);threshold:int=Field(default=201,ge=0,le=500);profile:str='general'
class Csv(BaseModel):
    csv:str=Field(min_length=1,max_length=8_000_000)
def df(req):return pd.DataFrame([r.model_dump() for r in req.rows])
def safe(fn,*args,**kw):
    try:return fn(*args,**kw)
    except (ValueError,KeyError,TypeError) as e:raise HTTPException(422,str(e)) from None
    except (RuntimeError,ImportError) as e:raise HTTPException(503,str(e)) from None
@lru_cache(maxsize=8)
def load(path,mtime):return joblib.load(path)
def model(p,h):
    if p not in advanced.POLLUTANTS:raise HTTPException(422,'Unsupported pollutant')
    path=ROOT/f'advanced_{p}_{h}.joblib'
    if not path.exists():raise HTTPException(503,f'Train {p} at {h}h first using advanced CLI')
    return load(path,path.stat().st_mtime_ns)
def vm():
    path=ROOT/'virtual.joblib'
    if not path.exists():raise HTTPException(503,'Train virtual model using virtual CLI first')
    return load(path,path.stat().st_mtime_ns)
@router.get('/status')
def status():return {'models':[p.stem.removeprefix('advanced_') for p in ROOT.glob('advanced_*.joblib')],'virtual':(ROOT/'virtual.joblib').exists(),'providers':{k:bool(os.getenv(v)) for k,v in [('OpenAQ','OPENAQ_API_KEY'),('OpenWeather','OPENWEATHER_API_KEY'),('CPCB','DATA_GOV_API_KEY')]}}
@router.post('/csv')
def csv(req:Csv):
    d=safe(pd.read_csv,io.StringIO(req.csv));
    if not {'timestamp','station','pm25'}.issubset(d):raise HTTPException(422,'CSV must contain timestamp, station, pm25')
    if len(d)>30000:raise HTTPException(422,'Browser input limited to 30,000 rows; use CLI for larger datasets')
    return json.loads(d.to_json(orient='records'))
@router.post('/forecast')
def forecast(req:History):return safe(advanced.infer,df(req),model(req.pollutant,req.horizon))
@router.post('/explain')
def explain(req:History):return safe(advanced.infer,df(req),model(req.pollutant,req.horizon),True)
@router.post('/global-explain')
def global_explain(req:History):
    a=model(req.pollutant,req.horizon)
    # Use at most 150 recent usable feature rows; these are sample-specific, not training-global claims.
    f=safe(advanced.prepare,df(req),req.pollutant);f=f[f.current.notna()].sort_values('timestamp').tail(150)
    if f.empty:raise HTTPException(422,'No usable rows')
    name=next((n for n in ('random_forest','xgboost') if n in a['models']),None)
    if not name:raise HTTPException(503,'No tree model available')
    try:
        import shap
        ex=shap.TreeExplainer(a['models'][name]);v=ex(advanced.array(f,a)).values
    except ImportError:raise HTTPException(503,'Install SHAP from requirements-advanced.txt') from None
    return {'model':name,'sample_rows':len(f),'scope':'Recent supplied observations, not causal attribution','importance':sorted([{'feature':k,'mean_abs_shap':float(x)} for k,x in zip(advanced.COLS,np.abs(v).mean(axis=0))],key=lambda x:-x['mean_abs_shap'])}
@router.post('/aqi')
def aqi(req:History):return safe(env.aqi,df(req))
@router.post('/forecast-aqi')
def forecast_aqi(req:History):
    d=df(req);d['timestamp']=pd.to_datetime(d.timestamp,utc=True);end=d.timestamp.max();rows={};trained=[]
    for p in advanced.POLLUTANTS:
        if not d[p].notna().any():continue
        if not all((ROOT/f'advanced_{p}_{h}.joblib').exists() for h in range(1,req.horizon+1)):continue
        trained.append(p)
        for h in range(1,req.horizon+1):
            for r in safe(advanced.infer,d,model(p,h)):
                key=(r['station'],end+pd.Timedelta(hours=h));rows.setdefault(key,{'station':key[0],'timestamp':key[1]})[p]=r['prediction']
    if not rows or len(trained)<3 or not any(p in trained for p in ('pm25','pm10')):raise HTTPException(503,'Train contiguous hourly models (1..h) for at least three pollutants including PM before AQI forecast')
    for p in advanced.POLLUTANTS:
        if p not in trained:d[p]=None
    joined=pd.concat([d,pd.DataFrame(rows.values())],ignore_index=True);result=safe(env.aqi,joined,'mixed_observed_and_predicted');return [r for r in result if pd.Timestamp(r['timestamp'])==end+pd.Timedelta(hours=req.horizon)]
@router.post('/scenario')
def scenario(req:Scenario):
    a=model(req.pollutant,req.horizon);d=df(req);base=safe(advanced.infer,d,a);t=pd.to_datetime(d.timestamp,utc=True);mask=t==t.max();allowed={'temperature':(-80,65),'humidity':(0,100),'wind_speed':(0,50),'wind_direction':(0,360),'rainfall':(0,500),'pm25':(0,2000),'pm10':(0,3000)}
    for k,v in req.changes.items():
        if k not in allowed or not allowed[k][0]<=v<=allowed[k][1]:raise HTTPException(422,'Invalid scenario field/value '+k)
        d.loc[mask,k]=v
    d.loc[mask&d.station.isin(req.outage_stations),req.pollutant]=None;after=safe(advanced.infer,d,a);return {'kind':'hypothetical_noncausal','baseline':base,'scenario':after,'changes':req.changes,'note':'Only forecast-origin features altered; not a causal intervention.'}
@router.post('/virtual')
def virtual(req:Spatial):
    ss=[s.model_dump() for s in req.stations]
    for s in ss:
        if s['station'] in req.failed:s['pm25']=None
    return safe(env.virtual,ss,req.wind_direction)
@router.post('/movement')
def movement(req:Spatial):return safe(env.movement,[s.model_dump() for s in req.stations],req.wind_speed,req.wind_direction,req.horizon)
@router.post('/heatmap')
def heatmap(req:Spatial):
    ss=[s.model_dump() for s in req.stations if s.pm25 is not None]
    if len(ss)<3:raise HTTPException(422,'At least 3 observed stations required for interpolation')
    lat=np.array([s['lat'] for s in ss]);lon=np.array([s['lon'] for s in ss]);cells=[]
    if np.ptp(lat)==0 or np.ptp(lon)==0:raise HTTPException(422,'Need a two-dimensional station network')
    for x in np.linspace(lat.min(),lat.max(),15):
        for y in np.linspace(lon.min(),lon.max(),15):
            e=env.interpolate(x,y,ss,req.wind_direction)
            if e:cells.append({'lat':float(x),'lon':float(y),**e})
    return {'kind':'interpolated_field','cells':cells}
@router.post('/route')
def route(req:Route):
    if req.mode!='driving':raise HTTPException(422,'Configured OSRM profile supports driving only')
    for a,b in (req.start,req.end):
        if not -90<=a<=90 or not -180<=b<=180:raise HTTPException(422,'Invalid route coordinate')
    return safe(env.route_exposure,safe(live.routing,req.start,req.end),[s.model_dump() for s in req.stations])
@router.post('/recover-history')
def recover_history(req:History):
    a=vm();r=safe(recovery.recover,df(req),a);r=r[r.timestamp==r.timestamp.max()];return json.loads(r[['station','timestamp','pm25','recovered','estimated']].assign(radius=a['radius']).to_json(orient='records',date_format='iso'))
@router.post('/experiment')
def experiment(req:Experiment):
    # Prevent using a persisted model trained on another dataset: fit on request training split only.
    if len(req.rows)>12000:raise HTTPException(422,'Interactive experiment limited to 12,000 rows; use CLI for full datasets')
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        a=safe(recovery.train,df(req),Path(tmp)/'model.joblib',req.seed);return safe(recovery.benchmark,df(req),a,req.coordinates,req.seed,duration=req.duration)
@router.post('/alerts')
def alerts(req:AlertRequest):return safe(env.alerts,req.aqi,req.predictions,req.threshold,req.profile)
@router.get('/live/{provider}')
def get_live(provider:str,lat:float=Query(ge=-90,le=90),lon:float=Query(ge=-180,le=180),city:str=Query(default='Hyderabad',max_length=80)):
    if provider=='openaq':return safe(live.openaq,lat,lon)
    if provider=='openweather':return safe(live.openweather,lat,lon)
    if provider=='cpcb':return safe(live.cpcb,city)
    raise HTTPException(404,'Unknown provider')
@router.get('/report-preview/{name}')
def preview(name:str):
    if name not in ('advanced_metrics','advanced_predictions','spike_metrics','losses','virtual_metrics','robustness'):raise HTTPException(404,'Unknown report')
    path=ROOT/(name+'.csv')
    if not path.exists():raise HTTPException(503,'No completed experiment')
    d=pd.read_csv(path,nrows=5000)
    return json.loads(d.to_json(orient='records'))
@router.get('/reports/{name}')
def reports(name:str):
    if name not in ('advanced_metrics','advanced_predictions','spike_metrics','losses','virtual_metrics','advanced_manifest','robustness'):raise HTTPException(404,'Unknown report')
    path=ROOT/(name+('.json' if name=='advanced_manifest' else '.csv'))
    if not path.exists():raise HTTPException(503,'No completed experiment')
    return FileResponse(path,filename=path.name)
