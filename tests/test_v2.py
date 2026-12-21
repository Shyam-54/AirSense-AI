import numpy as np,pandas as pd,pytest,joblib
from fastapi.testclient import TestClient
from airsense.api import app
from airsense import advanced,environment as env,recovery
from test_core import fixture

def test_aqi_requirements():
    d=fixture(); d['pm25']=60.;d['pm10']=100.;d['no2']=40.;a=env.aqi(d);assert a[0]['aqi']==100 and a[0]['category']=='Satisfactory'
    d['no2']=None;assert env.aqi(d)[0]['aqi'] is None
    assert env.aqi(d.iloc[:12])[0]['aqi'] is None
    assert env.subindex('pm25',10000)==500

def test_spatial():
    ss=[{'station':'A','lat':17.,'lon':78.,'pm25':20.},{'station':'B','lat':17.,'lon':78.02,'pm25':60.},{'station':'C','lat':17.01,'lon':78.01,'pm25':None}];r=env.virtual(ss);assert r[2]['status']=='virtual';assert 20<=r[2]['recovery']['estimate']<=60
    assert env.interpolate(0,0,ss) is None
    assert env.movement(ss,2,270,6)['kind']=='hypothetical_wind_advection'

def test_route():
    ss=[{'station':'A','lat':17.,'lon':78.,'pm25':20.},{'station':'B','lat':17.,'lon':78.02,'pm25':60.}];r={'geometry':{'type':'LineString','coordinates':[[78,17],[78.02,17]]},'duration':600,'distance':2000,'legs':[{'annotation':{'duration':[600]}}]};result=env.route_exposure([r,{**r,'duration':600}],ss);assert result['lower_exposure'] is not None;assert result['routes'][0]['exposure_ug_h_m3']>0
    assert env.route_exposure([r],[])['lower_exposure'] is None

def test_virtual_learned(tmp_path):
    d=fixture();a=recovery.train(d,tmp_path/'v.joblib');d.loc[d.index[-1],'pm25']=np.nan;r=recovery.recover(d,a);assert r.estimated.sum()==1;assert r.recovered.notna().all()
    assert len(recovery.benchmark(d,a,percentages=(0,10)))==16

def test_advanced_models_and_shap(tmp_path):
    pytest.importorskip('torch');pytest.importorskip('xgboost');pytest.importorskip('shap');d=fixture();d.loc[d.index%91<5,'pm25']+=75
    metrics=advanced.train(d,tmp_path,horizons=(6,),epochs=1,max_train=2500);a=joblib.load(tmp_path/'advanced_pm25_6.joblib');assert set(a['models'])=={'random_forest','xgboost','lstm','gru'};assert len(metrics)>=7
    r=advanced.infer(d,a,True);assert len(r)==2;assert abs(sum(r[0]['weights'].values())-1)<1e-6;assert r[0]['lower']<=r[0]['prediction']<=r[0]['upper'];assert 'spike_probability' in r[0];ex=r[0]['explanation'];assert np.isclose(ex['base']+sum(ex['contributions'].values()),r[0]['individual'][ex['model']],atol=1e-4)

def test_api(tmp_path,monkeypatch):
    from airsense import platform
    monkeypatch.setattr(platform,'ROOT',tmp_path);c=TestClient(app)
    assert c.get('/').status_code==200;assert c.get('/dashboard/app.js').status_code==200;assert c.get('/v2/status').json()['models']==[]
    rows=[{'station':'A','timestamp':f'2020-01-01T{i:02d}:00:00Z','pm25':60,'pm10':100,'no2':40} for i in range(24)]
    assert c.post('/v2/aqi',json={'rows':rows}).json()[0]['aqi']==100
    assert c.post('/v2/forecast',json={'rows':rows}).status_code==503
    assert c.post('/v2/forecast-aqi',json={'rows':rows}).status_code==503
    assert c.post('/v2/heatmap',json={'stations':[{'station':'A','lat':1,'lon':1,'pm25':30}]}).status_code==422
    assert c.post('/v2/alerts',json={'aqi':[{'station':'A','aqi':250,'category':'Poor'}]}).json()[0]['type']=='aqi'

def test_era5():
    from airsense.datasets import merge_era5
    a=pd.DataFrame([{'timestamp':'2020-01-01T00:00:00Z','station':'A','pm25':15}]);w=a[['timestamp','station']].assign(t2m=293.15,d2m=288.15,u10=3.,v10=4.,tp=.001)
    r=merge_era5(a,w).iloc[0];assert r.temperature==20 and r.wind_speed==5 and r.rainfall==1

def test_robustness(tmp_path):
    from airsense.robustness import run
    d=fixture();third=d[d.station=='A'].copy();third['station']='C';third['pm25']+=4;d=pd.concat([d,third],ignore_index=True)
    coords={'A':(17.,78.),'B':(17.01,78.02),'C':(17.02,78.)};r=run(d,tmp_path/'robust.csv',coords,6,percentages=(0,10));assert len(r)==20
    for mode in ('random','outage'):
        for pct in (0,10):assert len({x['matched_origins'] for x in r if x['mode']==mode and x['missing_percent']==pct})==1

def test_provider_mock_and_persistence(tmp_path,monkeypatch):
    from airsense import live
    monkeypatch.setenv('OPENWEATHER_API_KEY','test-only');monkeypatch.setenv('AIRSENSE_DB',str(tmp_path/'snapshots.sqlite'))
    def fake(url,*a,**k):return {'list':[{'dt':100,'components':{'pm2_5':15}}]} if 'air_pollution' in url else {'main':{'temp':20}}
    monkeypatch.setattr(live,'get',fake);r=live.openweather(17,78);assert r['kind']=='provider_estimate' and 'retrieved_at' in r
    assert (tmp_path/'snapshots.sqlite').exists()
