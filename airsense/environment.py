"""AQI, spatial estimation, alerts and exposure. No fabricated observations."""
import math
import numpy as np
import pandas as pd
from .advanced import POLLUTANTS
from .core import normalize

BP={'pm25':[30,60,90,120,250],'pm10':[50,100,250,350,430],'no2':[40,80,180,280,400],'so2':[40,80,380,800,1600],'co':[1,2,10,17,34],'o3':[50,100,168,208,748],'nh3':[200,400,800,1200,1800],'pb':[.5,1,2,3,3.5]}
CATEGORIES=['Good','Satisfactory','Moderately polluted','Poor','Very poor','Severe']
COLORS=['#00b050','#92d050','#ffff00','#ff6600','#ff0000','#c00000']
def category(i):
    n=int(np.searchsorted([50,100,200,300,400],i,side='left'));return CATEGORIES[n],COLORS[n]
def subindex(p,c):
    if p not in BP or not np.isfinite(c) or c<0:raise ValueError('Invalid concentration')
    b=BP[p]; levels=[50,100,200,300,400];step=.1 if p in ('co','pb') else 1
    # Round to the resolution of CPCB's table. CO/Pb ranges share some boundary points;
    # assign exact upper boundaries to the lower category.
    c=round(c/step)*step
    if c>b[-1]:return min(500,400+100*(c-b[-1])/(b[-1]-b[-2]))
    for j,upper in enumerate(b):
        if c<=upper+1e-9:
            lower=0 if j==0 else b[j-1]+step;lo=0 if j==0 else levels[j-1]+1
            return float(lo+(levels[j]-lo)*max(0,c-lower)/(upper-lower))
    return 500.

def aqi(frame,kind='historical_observation'):
    d=frame.copy();d['timestamp']=pd.to_datetime(d.timestamp,utc=True,errors='raise');out=[]
    if d.duplicated(['station','timestamp']).any() or not d.timestamp.eq(d.timestamp.dt.floor('h')).all():raise ValueError('Unique hourly station timestamps required')
    for s,g in d.groupby('station'):
        end=g.timestamp.max(); vals={};excluded={};counts={}
        for p in POLLUTANTS:
            if p not in g:continue
            hours=8 if p in ('co','o3') else 24;required=8 if hours==8 else 16
            q=g[(g.timestamp>end-pd.Timedelta(hours=hours))];v=pd.to_numeric(q[p],errors='coerce');v=v.where(np.isfinite(v)&(v>=0));counts[p]=int(v.count())
            if v.count()<required:excluded[p]='Insufficient hourly data';continue
            avg=float(v.mean())
            if p=='o3' and avg>208:excluded[p]='High-ozone special one-hour method not implemented';continue
            vals[p]={'average':avg,'hours':hours,'subindex':round(subindex(p,avg),2)}
        idx=None;dom=None;cat=None;color=None
        if len(vals)>=3 and any(p in vals for p in ('pm25','pm10')) and not excluded.get('o3','').startswith('High-ozone'):
            dom=max(vals,key=lambda p:vals[p]['subindex']);idx=round(vals[dom]['subindex']);cat,color=category(idx)
        out.append({'station':str(s),'timestamp':str(end),'aqi':idx,'category':cat,'color':color,'dominant':dom,'pollutants':vals,'counts':counts,'excluded':excluded,'kind':kind,'note':'Research approximation of CPCB breakpoints; not an official AQI. CO mg/m³, others µg/m³. Requires 16/24 or 8/8 readings; high ozone special cases suppress overall index.'})
    return out

def distance(a,b):
    lat1,lon1,lat2,lon2=map(math.radians,[a[0],a[1],b[0],b[1]]);h=math.sin((lat2-lat1)/2)**2+math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2;return 6371*2*math.asin(min(1,math.sqrt(h)))
def bearing(a,b):
    p1,p2=map(math.radians,[a[0],b[0]]);dl=math.radians(b[1]-a[1]);return math.degrees(math.atan2(math.sin(dl)*math.cos(p2),math.cos(p1)*math.sin(p2)-math.sin(p1)*math.cos(p2)*math.cos(dl)))%360

def interpolate(lat,lon,stations,wind_direction=None,max_km=30,min_neighbors=2,exclude=None):
    candidates=[]
    for s in stations:
        if s.get('station')==exclude or s.get('pm25') is None:continue
        val=float(s['pm25']);dist=distance((lat,lon),(s['lat'],s['lon']))
        if not math.isfinite(val) or val<0 or dist>max_km:continue
        if dist<.02:return {'estimate':val,'spread':0.,'neighbors':1,'nearest_km':dist,'kind':'station_at_location'}
        w=1/max(dist,.2)**2
        if wind_direction is not None:
            # Meteorological wind direction is FROM; downwind bearing is +180°.
            angle=math.radians(bearing((s['lat'],s['lon']),(lat,lon))-(wind_direction+180));w*=.25+.75*(1+math.cos(angle))/2
        candidates.append((dist,w,val))
    if len(candidates)<min_neighbors:return None
    d,w,v=np.array(candidates).T;mean=float(np.average(v,weights=w));return {'estimate':mean,'spread':float(np.sqrt(np.average((v-mean)**2,weights=w))),'neighbors':len(v),'nearest_km':float(min(d)),'kind':'spatial_estimate','note':'Neighbor disagreement, not a calibrated confidence interval.'}

def virtual(stations,wind_direction=None):
    return [{**s,'status':'physical' if s.get('pm25') is not None else 'virtual' if (e:=interpolate(s['lat'],s['lon'],stations,wind_direction,exclude=s['station'])) else 'unavailable',**({'recovery':e} if s.get('pm25') is None else {})} for s in stations]

def movement(stations,wind_speed,wind_direction,horizon):
    # Translate the current field by a bounded wind vector; no emissions, chemistry or dispersion model.
    km=wind_speed*3.6*horizon;angle=math.radians((wind_direction+180)%360);out=[]
    for s in stations:
        lat,lon=s['lat'],s['lon'];origin=(lat-km*math.cos(angle)/111,lon-km*math.sin(angle)/(111*max(.1,math.cos(math.radians(lat)))))
        e=interpolate(*origin,stations,max_km=30) if -90<=origin[0]<=90 and -180<=origin[1]<=180 else None
        out.append({'station':s['station'],'lat':lat,'lon':lon,'upwind_origin':origin,'estimated_pm25':None if e is None else e['estimate'],'spread':None if e is None else e['spread']})
    return {'kind':'hypothetical_wind_advection','horizon_hours':horizon,'wind_travel_km':km,'locations':out,'note':'Simplified constant-wind translation of existing field, not a validated dispersion or pollution forecast. No estimate outside support.'}

def route_exposure(routes,stations):
    results=[]
    for i,r in enumerate(routes):
        coords=r['geometry']['coordinates'];leg=r['legs'][0];dur=leg.get('annotation',{}).get('duration',[])
        if len(dur)!=len(coords)-1: # do not invent timing; proportional distance fallback explicitly marked
            ds=np.array([distance((a[1],a[0]),(b[1],b[0])) for a,b in zip(coords,coords[1:])]);dur=(ds/ds.sum()*r['duration']).tolist() if ds.sum()>0 else []
            method='distance-proportional estimated segment duration'
        else:method='routing-service segment durations'
        known=0.;exposure=0.;hot=[]
        for a,b,t in zip(coords,coords[1:],dur):
            e=interpolate((a[1]+b[1])/2,(a[0]+b[0])/2,stations)
            if e is not None:known+=t;exposure+=e['estimate']*t/3600;hot.append(e['estimate'])
        coverage=known/r['duration'] if r['duration']>0 else 0;results.append({'route':i+1,'distance_km':r['distance']/1000,'duration_min':r['duration']/60,'coverage':min(1,coverage),'exposure_ug_h_m3':exposure if coverage>=.999 else None,'peak_estimated_pm25':max(hot) if hot else None,'geometry':r['geometry'],'timing_method':method})
    usable=[x for x in results if x['exposure_ug_h_m3'] is not None];best=min(usable,key=lambda x:x['exposure_ug_h_m3']) if len(usable)==len(results) and len(results)>1 else None
    for r in results:r['relative_reduction']=None if best is None or not r['exposure_ug_h_m3'] else 1-best['exposure_ug_h_m3']/r['exposure_ug_h_m3']
    return {'routes':results,'fastest':min(results,key=lambda x:x['duration_min'])['route'] if results else None,'shortest':min(results,key=lambda x:x['distance_km'])['route'] if results else None,'lower_exposure':best['route'] if best else None,'note':'Relative outdoor concentration-time proxy, static snapshot, not personal dose or safe-route guarantee.'}

def alerts(aqi_rows,predictions,threshold=200,profile='general'):
    out=[]
    for r in aqi_rows:
        if r.get('aqi') is not None and r['aqi']>=threshold:out.append({'station':r['station'],'type':'aqi','message':f"AQI {r['aqi']} — {r.get('category','')}. Reduce prolonged strenuous outdoor activity; follow local advisories."})
    for r in predictions:
        if r.get('spike_probability',0)>=.5:out.append({'station':r['station'],'type':'spike','message':'Model indicates elevated probability of a pollution spike; check updated readings.'})
        if r.get('availability',1)<.9:out.append({'station':r['station'],'type':'sensor','message':'Recent sensor gaps reduce forecast reliability.'})
        if r.get('upper',0)-r.get('lower',0)>max(20,r.get('prediction',0)):out.append({'station':r['station'],'type':'uncertainty','message':'Wide prediction interval. Treat forecast cautiously.'})
    if profile in ('children','elderly','sensitive','outdoor workers','athletes'):
        for x in out:x['message']+=' Consider shortening intense outdoor activity and following official guidance for your group.'
    return out
