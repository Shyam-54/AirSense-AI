import numpy as np,pandas as pd,pytest,joblib
from airsense.core import normalize,features,split_masks,train,forecast,recovery_experiment,calibrate

def fixture():
    rng=np.random.default_rng(7); t=pd.date_range('2020-01-01',periods=1000,freq='h',tz='UTC'); rows=[]
    for s,offset in [('A',0),('B',10)]:
        for i,x in enumerate(t): rows.append({'timestamp':x,'station':s,'pm25':float(50+offset+10*np.sin(i/20)+rng.normal()),'temperature':20,'wind_speed':2})
    return pd.DataFrame(rows)

def test_causal_features():
    d=fixture(); a=features(normalize(d)); d.loc[d.timestamp>pd.Timestamp('2020-01-10',tz='UTC'),'pm25']=900; b=features(normalize(d)); mask=a.timestamp<=pd.Timestamp('2020-01-10',tz='UTC'); pd.testing.assert_frame_equal(a[mask],b[mask])

def test_recovery_keeps_observation():
    d=normalize(fixture()); i=100; d.loc[i,'pm25']=np.nan; a=features(d); assert a.loc[i,'estimated']; assert np.isnan(a.loc[i,'pm25']); assert a.loc[i,'current']==d.loc[(d.station=='B')&(d.timestamp==d.loc[i,'timestamp']),'pm25'].iloc[0]

def test_split():
    d=normalize(fixture()); masks=split_masks(d,48)
    for a,b in zip(masks,masks[1:]): assert d.loc[a,'timestamp'].max()+pd.Timedelta(hours=48)<d.loc[b,'timestamp'].min()

def test_train_forecast(tmp_path):
    d=fixture(); results=train(d,tmp_path,horizons=(6,)); assert len(results)==4; a=joblib.load(tmp_path/'model_6.joblib'); rows=forecast(d,a); assert len(rows)==2; assert all(abs(sum(r['weights'].values())-1)<1e-9 and r['lower']<=r['pm25']<=r['upper'] for r in rows)

def test_outage():
    results=recovery_experiment(fixture(),percentages=(0,50),mode='outage'); assert len(results)==6; assert all(r['masked']==0 for r in results[:3]); assert all(r['masked']>0 for r in results[3:])

def test_duplicate_rejected():
    d=fixture(); with_duplicate=pd.concat([d,d.iloc[:1]]); pytest.raises(ValueError,normalize,with_duplicate)

def test_interval(): assert calibrate(np.arange(1,21))==19
