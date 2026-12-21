"""Credential-gated provider adapters. Upstream results cached and persisted without pretending to be physical observations."""
import os,time,json,sqlite3,threading
from datetime import datetime,timezone
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError,URLError
from pathlib import Path
LOCK=threading.Lock();CACHE={}
def get(url,params=None,headers=None,ttl=180):
    query=url+'?'+urlencode(params) if params else url
    key=(query,tuple(sorted((headers or {}).items())))
    with LOCK:
        if key in CACHE and time.monotonic()-CACHE[key][0]<ttl:return CACHE[key][1]
    for attempt in range(2):
        try:
            with urlopen(Request(query,headers={'User-Agent':'AirSense-AI-research/2.0',**(headers or {})}),timeout=12) as res:data=json.load(res)
            with LOCK:
                if len(CACHE)>=128:CACHE.pop(next(iter(CACHE)))
                CACHE[key]=(time.monotonic(),data)
            return data
        except HTTPError as e:
            if e.code<500 or attempt:raise RuntimeError(f'Provider HTTP {e.code}; check credentials, quota or availability') from None
        except (URLError,TimeoutError):
            if attempt:raise RuntimeError('Provider unavailable') from None
        time.sleep(.5)

def persist(source,data):
    data={**data,'retrieved_at':datetime.now(timezone.utc).isoformat()}
    path=Path(os.getenv('AIRSENSE_DB','data/live.sqlite'));path.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE IF NOT EXISTS snapshots(source TEXT, retrieved TEXT, payload TEXT)');db.execute('CREATE INDEX IF NOT EXISTS snapshots_time ON snapshots(source,retrieved)');db.execute('INSERT INTO snapshots VALUES(?,?,?)',(source,datetime.now(timezone.utc).isoformat(),json.dumps(data)))
    return data

def openweather(lat,lon):
    key=os.getenv('OPENWEATHER_API_KEY');
    if not key:raise ValueError('Set OPENWEATHER_API_KEY on backend')
    args={'lat':lat,'lon':lon,'appid':key};a=get('https://api.openweathermap.org/data/2.5/air_pollution',args);w=get('https://api.openweathermap.org/data/2.5/weather',{**args,'units':'metric'})
    return persist('openweather',{'source':'OpenWeather','kind':'provider_estimate','latitude':lat,'longitude':lon,'air':a.get('list',[]),'weather':w,'note':'Provider pollution estimates; provider AQI 1–5 is not CPCB AQI. CO is µg/m³ in provider response.'})
def openaq(lat,lon,radius=25000):
    key=os.getenv('OPENAQ_API_KEY');
    if not key:raise ValueError('Set OPENAQ_API_KEY on backend')
    hdr={'X-API-Key':key};loc=get('https://api.openaq.org/v3/locations',{'coordinates':f'{lat},{lon}','radius':radius,'limit':10},hdr);rows=[]
    for s in loc.get('results',[]):
        latest=get(f"https://api.openaq.org/v3/locations/{int(s['id'])}/latest",headers=hdr);sensors={x['id']:x.get('parameter',{}) for x in s.get('sensors',[])}
        for m in latest.get('results',[]):rows.append({'station':s['name'],'location_id':s['id'],'parameter':sensors.get(m.get('sensorsId'),{}),'measurement':m,'coordinates':s.get('coordinates'),'provider':s.get('provider')})
    return persist('openaq',{'kind':'provider_reported_measurements','source':'OpenAQ v3','rows':rows,'note':'Latest values may differ in time and units; not a synchronous hourly AQI dataset.'})
def cpcb(city):
    key=os.getenv('DATA_GOV_API_KEY'); resource=os.getenv('CPCB_RESOURCE_ID','3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69')
    if not key:raise ValueError('Set DATA_GOV_API_KEY on backend')
    data=get('https://api.data.gov.in/resource/'+resource,{'api-key':key,'format':'json','limit':100,'filters[city]':city});return persist('cpcb',{'source':'data.gov.in CPCB resource','kind':'provider_reported_summary','rows':data.get('records',[]),'note':'Provider summaries; check reported timestamps and averaging periods before AQI use.'})
def routing(start,end):
    base=os.getenv('OSRM_URL','https://router.project-osrm.org').rstrip('/');p=f'{start[1]},{start[0]};{end[1]},{end[0]}'
    d=get(f'{base}/route/v1/driving/{p}',{'alternatives':'true','geometries':'geojson','overview':'full','annotations':'duration,distance'},ttl=600)
    if d.get('code')!='Ok':raise RuntimeError('Routing provider did not return a route')
    return d['routes']
