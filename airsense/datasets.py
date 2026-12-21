"""Import local ERA5 hourly exports; no credentials or reanalysis download assumed."""
import numpy as np,pandas as pd

def merge_era5(observations,weather):
    """Weather CSV must contain station,timestamp,t2m,d2m,u10,v10,tp; K, m/s, m per hour.
    Pre-match ERA5 grid cells to station coordinates and deaccumulate precipitation upstream.
    """
    keys=['station','timestamp'];required=set(keys+['t2m','d2m','u10','v10','tp'])
    if not required.issubset(weather):raise ValueError('ERA5 CSV missing fields: '+str(required-set(weather)))
    obs=observations.copy();w=weather.copy()
    for d in (obs,w):
        d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
        if d.duplicated(keys).any() or not d.timestamp.eq(d.timestamp.dt.floor('h')).all():raise ValueError('ERA5 and observations require unique hourly station timestamps')
    w['temperature']=w.t2m-273.15;dew=w.d2m-273.15;temp=w.temperature
    w['humidity']=(100*np.exp(17.625*dew/(243.04+dew)-17.625*temp/(243.04+temp))).clip(0,100)
    w['wind_speed']=np.hypot(w.u10,w.v10);w['wind_direction']=(np.degrees(np.arctan2(-w.u10,-w.v10))+360)%360;w['rainfall']=w.tp*1000
    cols=['temperature','humidity','wind_speed','wind_direction','rainfall'];return obs.drop(columns=cols,errors='ignore').merge(w[keys+cols],on=keys,how='left',validate='one_to_one')
