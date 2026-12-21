import pandas as pd,numpy as np,pytest
from datetime import datetime,timedelta
from fastapi.testclient import TestClient
from airsense.api import app
from airsense import hyderabad as h,hyd_history as hist

def test_portal_and_legacy():
    c=TestClient(app);assert 'Know your air.' in c.get('/').text;assert c.get('/portal/scene.js').status_code==200;assert c.get('/dashboard/').status_code==200;assert len(c.get('/hyd/areas').json())==28

def test_parser_and_conflicts(tmp_path):
    p=tmp_path/'x.csv';p.write_text('January-2017,'+','.join(f'{i:02d}:00:00' for i in range(24))+'\n1,'+','.join(['70']*24)+'\n2,'+','.join(['90']*24)+'\n')
    d=hist.parse_wide(p,'Test station');assert len(d)==48;assert d.timestamp.iloc[0].isoformat()=='2016-12-31T18:30:00+00:00';assert len(hist.normalize(pd.concat([d,d])))==48
    v=d.iloc[[0]].assign(aqi=10);assert len(hist.normalize(pd.concat([d,v])))==47

def test_train_history(tmp_path,monkeypatch):
    monkeypatch.setattr(hist,'DATA',tmp_path);t=pd.date_range('2022-01-01',periods=1200,freq='h',tz='Asia/Kolkata');d=pd.DataFrame({'station':'Station A','timestamp':t,'aqi':80+30*np.sin(np.arange(len(t))/13) });hist.prepare(tmp_path,manual=None) if False else None
    d.to_csv(tmp_path/'hourly_aqi.csv',index=False);hist.train(tmp_path,max_train=300);r=hist.replay('Station A',6);assert r['kind']=='historical_replay';assert r['lower']<=r['prediction']<=r['upper'];assert len(r['metrics'])==15

def fake_records(points):
    now=datetime.now(h.IST).replace(minute=0,second=0,microsecond=0);times=[(now+timedelta(hours=i)).strftime('%Y-%m-%dT%H:00') for i in range(50)]
    return [{'latitude':17.4,'longitude':78.4,'hourly':{'time':times,'pm2_5':[24]*50,'pm10':[50]*50}} for _ in points]

def test_regional_forecast_and_comparison(monkeypatch):
    monkeypatch.setattr(h,'regional',fake_records);monkeypatch.setattr(h.live,'get',lambda *a,**k:{'current':{'temperature_2m':24}});c=TestClient(app);r=c.get('/hyd/forecast?location=Uppal').json();assert r['kind']=='external_regional_model' and r['hourly'][0]['pm2_5']==24;assert c.get('/hyd/forecast?location=unknown').status_code==422
    r=c.get('/hyd/compare?location=Uppal').json();assert r['rows'] and 'not a validated' in r['note'];assert all(x['grid']==[17.4,78.4] for x in r['rows'])

def test_trip_proxy_and_no_false_safety(monkeypatch):
    monkeypatch.setattr(h,'regional',fake_records);monkeypatch.setattr(h,'ors',lambda *a:[{'geometry':{'type':'LineString','coordinates':[[78.55,17.40],[78.35,17.44]]},'distance':23000,'duration':3600}]);c=TestClient(app);r=c.post('/hyd/trip',json={'start':'Uppal','end':'Gachibowli','departure':(datetime.now(h.IST)+timedelta(hours=1)).isoformat()}).json();assert r['routes'][0]['regional_exposure_proxy']==24;assert r['lower_exposure'] is None

def test_fresh_inference_and_rejection(tmp_path,monkeypatch):
    monkeypatch.setattr(hist,'DATA',tmp_path);t=pd.date_range('2022-01-01',periods=1200,freq='h',tz='Asia/Kolkata');d=pd.DataFrame({'station':'Station A','timestamp':t,'aqi':70+25*np.sin(np.arange(len(t))/19)});d.to_csv(tmp_path/'hourly_aqi.csv',index=False);hist.train(tmp_path,max_train=300)
    now=pd.Timestamp.now(tz='Asia/Kolkata').floor('h');fresh=d.tail(48).copy();fresh['timestamp']=pd.date_range(end=now,periods=48,freq='h');r=hist.current_forecast(fresh,6,now=now);assert r['kind']=='local_model_user_observations' and len(r['rows'])==1
    with pytest.raises(ValueError,match='preceding two hours'):hist.current_forecast(d.tail(48),6,now=now)
    with pytest.raises(ValueError,match='Unknown stations'):hist.current_forecast(fresh.assign(station='unknown'),6,now=now)
    c=TestClient(app);assert c.post('/hyd/local-forecast',json={'csv':fresh.to_csv(index=False),'horizon':6,'verified':True}).status_code==200;assert c.post('/hyd/local-forecast',json={'csv':fresh.to_csv(index=False),'horizon':6,'verified':False}).status_code==422

def test_recent_measured_station_filter(monkeypatch):
    from datetime import timezone
    now=datetime.now(timezone.utc)
    def reading(name,age,val):return {'station':name,'location_id':1,'parameter':{'name':'pm25','units':'µg/m³'},'measurement':{'value':val,'datetime':{'utc':(now-timedelta(hours=age)).isoformat()}},'coordinates':{'latitude':17.4,'longitude':78.4},'provider':{'name':'Test fixture'}}
    monkeypatch.setattr(h.live,'openaq',lambda *a,**k:{'rows':[reading('Fresh',.5,25),reading('Old',4,10),reading('Not comparable',2.8,5)]});r=TestClient(app).get('/hyd/measured').json();assert [x['station'] for x in r['rows']]==['Fresh']

def test_trip_windows(monkeypatch):
    monkeypatch.setattr(h,'regional',fake_records);r=TestClient(app).get('/hyd/trip-windows',params={'start':'Uppal','end':'Gachibowli','departure':(datetime.now(h.IST)+timedelta(hours=1)).isoformat()}).json();assert len(r['rows'])==12 and r['rows'][0]['regional_mean']==24
