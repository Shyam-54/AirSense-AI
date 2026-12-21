import argparse
from pathlib import Path
import pandas as pd
from .core import train,recovery_experiment

def uci(folder):
    files=list(Path(folder).rglob('PRSA_Data_*.csv'))
    if not files: raise ValueError('No extracted PRSA_Data_*.csv files found')
    d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True).drop_duplicates()
    d['timestamp']=pd.to_datetime(d[['year','month','day','hour']]).dt.tz_localize('Asia/Shanghai').dt.tz_convert('UTC')
    direction={k:i*22.5 for i,k in enumerate('N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW'.split())}
    d['wind_direction']=d.wd.map(direction)
    # Approximate relative humidity from air temperature and dew point.
    import numpy as np
    d['humidity']=100*np.exp(17.625*d.DEWP/(243.04+d.DEWP)-17.625*d.TEMP/(243.04+d.TEMP))
    d['CO']=d['CO']/1000 # UCI CO is µg/m³; CPCB uses mg/m³
    return d.rename(columns={'PM2.5':'pm25','PM10':'pm10','SO2':'so2','NO2':'no2','CO':'co','O3':'o3','TEMP':'temperature','WSPM':'wind_speed','RAIN':'rainfall'})[['timestamp','station','pm25','pm10','so2','no2','co','o3','temperature','humidity','wind_speed','wind_direction','rainfall']]

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['train','recovery','convert-uci','advanced','virtual','robustness','merge-era5']); p.add_argument('input'); p.add_argument('--out',default='artifacts'); p.add_argument('--seed',type=int,default=42); p.add_argument('--models',default='random_forest,xgboost,lstm,gru');p.add_argument('--pollutants',default='pm25');p.add_argument('--horizons',default='6,12,24,48');p.add_argument('--epochs',type=int,default=5);p.add_argument('--max-train',type=int,default=80000);p.add_argument('--coordinates');p.add_argument('--weather');a=p.parse_args()
    if a.action=='convert-uci': uci(a.input).to_csv(a.out,index=False); return
    d=pd.read_csv(a.input)
    if a.action=='merge-era5':
        from .datasets import merge_era5
        if not a.weather:raise ValueError('--weather ERA5.csv is required')
        merge_era5(d,pd.read_csv(a.weather)).to_csv(a.out,index=False)
    elif a.action=='train': train(d,a.out,seed=a.seed)
    elif a.action=='advanced':
        from .advanced import train as advanced_train
        advanced_train(d,a.out,tuple(map(int,a.horizons.split(','))),tuple(a.pollutants.split(',')),tuple(a.models.split(',')),a.seed,a.epochs,a.max_train)
    elif a.action=='virtual':
        from .recovery import train as fit,benchmark
        import json
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True);model=fit(d,out/'virtual.joblib',a.seed);coords=json.loads(Path(a.coordinates).read_text()) if a.coordinates else None;pd.DataFrame(benchmark(d,model,coords,a.seed)).to_csv(out/'virtual_metrics.csv',index=False)
    elif a.action=='robustness':
        from .robustness import run
        import json
        coords=json.loads(Path(a.coordinates).read_text()) if a.coordinates else None
        run(d,Path(a.out)/'robustness.csv',coords,int(a.horizons.split(',')[0]),a.seed)
    else:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(recovery_experiment(d,mode='random',seed=a.seed)+recovery_experiment(d,mode='outage',seed=a.seed)).to_csv(out/'recovery.csv',index=False)
if __name__=='__main__': main()
