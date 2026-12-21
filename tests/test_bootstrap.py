import json
import pandas as pd
import pytest
from airsense import hyd_history as h,bootstrap
from airsense.hyd_sources import RESOURCES

def test_manifest():
    assert len(RESOURCES)==14 and len({r['id'] for r in RESOURCES})==14
    assert all(r['source'].startswith('https://newdata.opencity.in/') for r in RESOURCES)

def test_cached_download_and_partial(tmp_path,monkeypatch):
    import airsense.hyd_sources as s
    monkeypatch.setattr(s,'RESOURCES',RESOURCES[:2]);old=tmp_path/'old';(old/'raw').mkdir(parents=True)
    (old/'raw'/RESOURCES[0]['path']).write_text('January-2017,'+','.join(f'{i:02d}:00:00' for i in range(24))+'\n1,'+','.join(['70']*24)+'\n')
    def fail(url):raise OSError('fixture unavailable')
    monkeypatch.setattr(h,'fetch',fail);out=tmp_path/'out';r=h.download(out,old);assert len(r)==1;assert json.loads((out/'download_status.json').read_text())['expected']==2
    d=h.prepare(out);assert len(d)==24;assert h.archive_analysis(out)['stations'][0]['mean']==70

def test_reject_non_hyd(tmp_path):
    p=tmp_path/'hourly_aqi.csv';pd.DataFrame({'station':['Beijing'],'timestamp':['2020-01-01 00:00'],'aqi':[70]}).to_csv(p,index=False)
    with pytest.raises(ValueError,match='unrecognized Hyderabad'):bootstrap.valid_archive(p)

def test_fallback_direct_url(tmp_path,monkeypatch):
    import airsense.hyd_sources as s
    monkeypatch.setattr(s,'RESOURCES',RESOURCES[:1]);calls=[]
    def fetch(url):
        calls.append(url)
        if len(calls)==1:raise OSError('fixture failed')
        return ('January-2017,'+','.join(f'{i:02d}:00:00' for i in range(24))+'\n1,'+','.join(['80']*24)+'\n').encode()
    monkeypatch.setattr(h,'fetch',fetch);r=h.download(tmp_path/'out',tmp_path/'old');assert len(calls)==2 and len(r)==1
