"""Hyderabad portal: external model guidance and separate archived local AQI experiments."""
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os, math, json
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from . import live, environment as env
from .hyd_history import DATA, historical_summary, replay
from urllib.request import Request, urlopen

router=APIRouter(prefix='/hyd',tags=['Hyderabad'])
IST=ZoneInfo('Asia/Kolkata')
# Approximate locality centres for search/routing, NOT physical sensor coordinates.
AREAS={'Uppal':(17.405,78.559),'Habsiguda':(17.416,78.542),'Tarnaka':(17.427,78.538),'Secunderabad':(17.439,78.501),'Begumpet':(17.445,78.465),'Kukatpally':(17.484,78.413),'Miyapur':(17.496,78.357),'Ameerpet':(17.437,78.448),'Banjara Hills':(17.415,78.435),'Jubilee Hills':(17.433,78.407),'Madhapur':(17.448,78.391),'HITEC City':(17.447,78.376),'Gachibowli':(17.440,78.348),'Kondapur':(17.469,78.357),'Financial District':(17.418,78.337),'Patancheru':(17.531,78.265),'Jeedimetla':(17.520,78.446),'Balanagar':(17.466,78.440),'Sanathnagar':(17.455,78.445),'Nacharam':(17.425,78.570),'LB Nagar':(17.345,78.552),'Dilsukhnagar':(17.368,78.525),'Charminar':(17.361,78.474),'Mehdipatnam':(17.395,78.432),'Shamshabad':(17.256,78.389),'Nehru Zoological Park':(17.350,78.451),'Kompally':(17.535,78.487),'Kokapet':(17.408,78.335)}
PARAMS=['pm2_5','pm10','carbon_monoxide','nitrogen_dioxide','sulphur_dioxide','ozone']
NOTE='CAMS global model via Open-Meteo (~45 km grid). Regional estimate, not station observation, street-level forecast or CPCB AQI. Nearby areas may share a grid cell.'
def area(name):
    if name not in AREAS: raise HTTPException(422,'Choose a supported Hyderabad locality')
    return AREAS[name]
def parse_time(s):
    try:
        t=datetime.fromisoformat(s.replace('Z','+00:00'));return t.replace(tzinfo=IST) if t.tzinfo is None else t.astimezone(IST)
    except (ValueError,AttributeError):raise HTTPException(422,'Invalid ISO date/time') from None

def regional(points):
    # Batch locations, cache provider data. Explicit source/grid metadata retained.
    if not points:return []
    try:
        a=live.get('https://air-quality-api.open-meteo.com/v1/air-quality',{'latitude':','.join(str(round(p[0],4)) for p in points),'longitude':','.join(str(round(p[1],4)) for p in points),'hourly':','.join(PARAMS),'domains':'cams_global','timezone':'Asia/Kolkata','forecast_days':3},ttl=900)
    except (RuntimeError,ValueError) as e:raise HTTPException(503,'Regional forecast provider unavailable: '+str(e)) from None
    if isinstance(a,dict):a=[a]
    if len(a)!=len(points):raise HTTPException(503,'Unexpected provider location count')
    return a

def series(record):
    h=record.get('hourly',{});ts=h.get('time',[]);out=[]
    for i,t in enumerate(ts):
        row={'time':t}
        for p in PARAMS:
            vals=h.get(p,[]);v=vals[i] if i<len(vals) else None;row[p]=v if isinstance(v,(int,float)) and math.isfinite(v) and v>=0 else None
        out.append(row)
    return out

def at(rec,t):
    key=t.astimezone(IST).replace(minute=0,second=0,microsecond=0).strftime('%Y-%m-%dT%H:00')
    return next((r for r in series(rec) if r['time']==key),None)
def grid(r):return [r.get('latitude'),r.get('longitude')]
@router.get('/areas')
def areas():return [{'name':n,'lat':p[0],'lon':p[1],'kind':'approximate_locality_center'} for n,p in AREAS.items()]
@router.get('/status')
def status():return {'historical':historical_summary(),'providers':{'Open-Meteo / CAMS':'No key; network required','OpenAQ':bool(os.getenv('OPENAQ_API_KEY')),'OpenWeather':bool(os.getenv('OPENWEATHER_API_KEY')),'CPCB':bool(os.getenv('DATA_GOV_API_KEY')),'openrouteservice':bool(os.getenv('OPENROUTESERVICE_API_KEY'))},'notification_mode':'Local browser while portal is open; not emergency monitoring'}
@router.get('/forecast')
def forecast(location:str='Uppal'):
    p=area(location);r=regional([p])[0];now=datetime.now(IST);rows=[x for x in series(r) if now.replace(minute=0,second=0,microsecond=0)<=parse_time(x['time'])<=now+timedelta(hours=48)]
    weather=None
    try:weather=live.get('https://api.open-meteo.com/v1/forecast',{'latitude':p[0],'longitude':p[1],'current':'temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m','wind_speed_unit':'ms','timezone':'Asia/Kolkata'},ttl=900).get('current')
    except (RuntimeError,ValueError):pass
    return {'location':location,'kind':'external_regional_model','source':'Open-Meteo / CAMS Global','grid':grid(r),'retrieved_at':now.isoformat(),'note':NOTE,'weather':weather,'hourly':rows}
@router.get('/compare')
def compare(location:str='Uppal',when:str|None=None,radius:float=Query(25,ge=1,le=60)):
    p=area(location);t=parse_time(when) if when else datetime.now(IST);now=datetime.now(IST)
    if t<now.replace(minute=0,second=0,microsecond=0) or t>now+timedelta(hours=48):raise HTTPException(422,'Choose a time within the next 48 hours')
    selected=sorted([(n,q,env.distance(p,q)) for n,q in AREAS.items() if env.distance(p,q)<=radius],key=lambda x:x[2])[:16]
    rs=regional([q for n,q,d in selected]);out=[]
    for (n,q,d),r in zip(selected,rs):
        row=at(r,t) or {};out.append({'location':n,'lat':q[0],'lon':q[1],'distance_km':round(d,1),'grid':grid(r),'pm25':row.get('pm2_5')})
    out.sort(key=lambda x:(x['pm25'] is None,x['pm25'] or 0,x['distance_km']))
    return {'rows':out,'time':t.isoformat(),'note':NOTE+' Sorting is descriptive only, not a validated cleaner-locality ranking. No confidence bounds provided by this endpoint.'}
@router.get('/historical')
def history(station:str|None=None,horizon:int=Query(6,ge=1,le=48)):
    try:return replay(station,horizon)
    except (ValueError,FileNotFoundError) as e:raise HTTPException(503,str(e)) from None
@router.get('/observations')
def observations(location:str='Uppal'):
    try:return live.openaq(*area(location),radius=25000)
    except (ValueError,RuntimeError) as e:raise HTTPException(503,str(e)) from None
class Trip(BaseModel):
    start:str; end:str; mode:str='driving-car'; departure:str
    extra_minutes:int=Field(default=15,ge=0,le=120)

def ors(start,end,mode):
    key=os.getenv('OPENROUTESERVICE_API_KEY')
    if not key:
        if mode!='driving-car':raise HTTPException(503,'Set OPENROUTESERVICE_API_KEY for walking/cycling routes')
        try:return live.routing(start,end)
        except (ValueError,RuntimeError) as e:raise HTTPException(503,str(e)) from None
    if mode not in ('driving-car','cycling-regular','foot-walking'):raise HTTPException(422,'Unsupported mode')
    body={'coordinates':[[start[1],start[0]],[end[1],end[0]]],'alternative_routes':{'target_count':3,'weight_factor':1.4,'share_factor':.7}}
    try:
        with urlopen(Request('https://api.openrouteservice.org/v2/directions/'+mode+'/geojson',data=json.dumps(body).encode(),headers={'Authorization':key,'Content-Type':'application/json','User-Agent':'AirSense research'},method='POST'),timeout=20) as resp:d=json.load(resp)
    except Exception:raise HTTPException(503,'Routing provider failed; check API access, quota or route availability') from None
    return [{'geometry':f['geometry'],'duration':f['properties']['summary']['duration'],'distance':f['properties']['summary']['distance']} for f in d.get('features',[])]
@router.post('/trip')
def trip(req:Trip):
    a,b=area(req.start),area(req.end);t=parse_time(req.departure);now=datetime.now(IST)
    if a==b:raise HTTPException(422,'Choose different locations')
    if t<now-timedelta(minutes=2) or t>now+timedelta(hours=47):raise HTTPException(422,'Departure must be within the next 47 hours')
    rs=ors(a,b,req.mode)
    if isinstance(rs,dict):rs=rs.get('routes',[])
    if not rs:raise HTTPException(503,'No routes returned')
    # Approximate regional concentration at route sample points, using distance proportional travel time.
    # Sample at most 8 segments per route, cap requests; no ranking on coarse grid.
    out=[]
    for i,r in enumerate(rs[:3]):
        coords=r['geometry']['coordinates'];dist=r['distance'];dur=r['duration'];pairs=list(zip(coords,coords[1:]));ds=[env.distance((x[1],x[0]),(y[1],y[0])) for x,y in pairs];total=sum(ds);points=[];times=[]
        if total>0 and dur>0:
            targets=[(j+.5)/8*total for j in range(8)];k=0;cum=0
            for target in targets:
                while k<len(ds)-1 and cum+ds[k]<target:cum+=ds[k];k+=1
                x,y=pairs[k];f=(target-cum)/max(ds[k],1e-9);points.append((x[1]+f*(y[1]-x[1]),x[0]+f*(y[0]-x[0])));times.append(t+timedelta(seconds=dur*target/total))
        exposure=None;coverage=0
        try:
            data=regional(points);values=[(at(rec,tm) or {}).get('pm2_5') for rec,tm in zip(data,times)];known=[v for v in values if v is not None];coverage=len(known)/len(points) if points else 0
            if coverage==1:exposure=round(sum(known)/len(known)*dur/3600,2)
        except HTTPException:pass
        out.append({'route':i+1,'distance_km':round(dist/1000,2),'duration_min':round(dur/60,1),'geometry':r['geometry'],'regional_exposure_proxy':exposure,'coverage':coverage})
    return {'routes':out,'fastest':min(out,key=lambda r:r['duration_min'])['route'],'shortest':min(out,key=lambda r:r['distance_km'])['route'],'lower_exposure':None,'note':'Travel duration is not live traffic. Exposure is a coarse regional outdoor concentration-time proxy (µg·h/m³), not personal inhaled dose. CAMS resolution cannot reliably identify a cleaner street route; no lower-exposure recommendation is made.'}

class LocalForecast(BaseModel):
    csv:str=Field(min_length=1,max_length=1_500_000)
    horizon:int=Field(default=6,ge=1,le=48)
    verified:bool=False
@router.post('/local-forecast')
def local_forecast(req:LocalForecast):
    from .hyd_history import current_forecast,HORIZONS
    import io
    if not req.verified:raise HTTPException(422,'Confirm current CSV contains genuine, compatible reported AQI observations')
    if req.horizon not in HORIZONS:raise HTTPException(422,'Select 1, 6, 12, 24 or 48 hours')
    try:return current_forecast(pd.read_csv(io.StringIO(req.csv)),req.horizon)
    except (ValueError,FileNotFoundError) as e:raise HTTPException(422,str(e)) from None

@router.get('/measured')
def measured(location:str='Uppal',radius:float=Query(25,ge=1,le=50)):
    try:r=live.openaq(*area(location),radius=int(radius*1000))
    except (ValueError,RuntimeError) as e:raise HTTPException(503,str(e)) from None
    now=datetime.now(timezone.utc);out=[]
    for x in r.get('rows',[]):
        par=x.get('parameter') or {};m=x.get('measurement') or {};co=x.get('coordinates') or {};val=m.get('value');t=(m.get('datetime') or {}).get('utc');unit=str(par.get('units','')).lower().replace('μ','µ')
        if par.get('name') not in ('pm25','pm2.5') or unit not in ('µg/m³','µg/m3','ug/m3','ug/m³') or not isinstance(val,(float,int)) or not math.isfinite(val) or val<0 or not t:continue
        try:dt=datetime.fromisoformat(t.replace('Z','+00:00'))
        except (ValueError,TypeError):continue
        if dt.tzinfo is None or not timedelta(0)<=now-dt<=timedelta(hours=3):continue
        lat=co.get('latitude');lon=co.get('longitude')
        if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in [lat,lon]):continue
        out.append({'station':x['station'],'lat':lat,'lon':lon,'pm25':val,'observed_at':dt.isoformat(),'provider':(x.get('provider') or {}).get('name'),'location_id':x['location_id']})
    if out:
        newest=max(x['observed_at'] for x in out);end=datetime.fromisoformat(newest);out=[x for x in out if end-datetime.fromisoformat(x['observed_at'])<=timedelta(hours=1)]
        # Multiple sensors at same station may disagree: keep individual entries rather than invent a station average.
    return {'rows':sorted(out,key=lambda x:x['pm25']),'note':'OpenAQ provider-reported PM2.5 observations, limited to within 3h of now and within one hour of the newest value. Averaging methods may differ by sensor; descriptive comparison only, no unmonitored-area or safety claim.'}

@router.get('/trip-windows')
def trip_windows(start:str,end:str,departure:str):
    a,b=area(start),area(end);t=parse_time(departure);now=datetime.now(IST)
    if t<now-timedelta(minutes=2) or t>now+timedelta(hours=47):raise HTTPException(422,'Departure must be within the next 47 hours')
    data=regional([a,b]);rows=[]
    for k in range(12):
        tm=t+timedelta(hours=k)
        if tm>now+timedelta(hours=48):break
        o,d=[(at(rec,tm) or {}).get('pm2_5') for rec in data]
        if o is not None and d is not None:rows.append({'departure':tm.isoformat(),'origin_pm25':o,'destination_pm25':d,'regional_mean':(o+d)/2})
    return {'rows':sorted(rows,key=lambda x:x['regional_mean']),'note':NOTE+' Ranked by mean of two endpoint grid values at each departure time; not route exposure, traffic-aware travel time, or a medical safety assessment.'}

@router.get('/archive-analysis')
def analysis_archive():
    from .hyd_history import archive_analysis
    try:return archive_analysis()
    except (ValueError,OSError) as e:raise HTTPException(503,str(e)) from None
