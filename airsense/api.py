import os,json
from pathlib import Path
from functools import lru_cache
import joblib,pandas as pd
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from .core import HORIZONS,forecast

ROOT=Path(os.environ.get('AIRSENSE_ARTIFACTS','data/hyderabad/pollutant_artifacts')).resolve()
app=FastAPI(title='AirSense AI · Hyderabad',version='4.0.0')
class Observation(BaseModel):
    timestamp:str
    station:str=Field(min_length=1,max_length=100)
    pm25:float|None=None
    temperature:float|None=None
    humidity:float|None=None
    wind_speed:float|None=None
    wind_direction:float|None=None
    rainfall:float|None=None
class ForecastRequest(BaseModel):
    rows:list[Observation]=Field(min_length=1,max_length=10000)

@lru_cache(maxsize=4)
def load(h):
    path=ROOT/f'model_{h}.joblib'
    if not path.is_file(): raise HTTPException(503,'Model unavailable; train using real historical observations first.')
    return joblib.load(path) # Only locally generated trusted artifacts.
@app.get('/health')
def health(): return {'status':'ok','trained_horizons':[h for h in HORIZONS if (ROOT/f'model_{h}.joblib').is_file()]}
@app.get('/research/manifest')
def manifest():
    p=ROOT/'manifest.json'
    if not p.is_file(): raise HTTPException(503,'No completed training run.')
    return json.loads(p.read_text())
@app.get('/research/{name}')
def research(name:str):
    if name not in ('metrics','predictions','recovery'): raise HTTPException(404,'Unknown report')
    p=ROOT/f'{name}.csv'
    if not p.is_file(): raise HTTPException(503,'No completed experiment for this report.')
    return FileResponse(p,media_type='text/csv',filename=p.name)
@app.post('/forecast/{horizon}')
def predict(horizon:int,request:ForecastRequest):
    if horizon not in HORIZONS: raise HTTPException(422,'Horizon must be 6, 12, 24 or 48 hours.')
    a=load(horizon)
    try:
        rows=forecast(pd.DataFrame([r.model_dump() for r in request.rows]),a)
    except (ValueError,TypeError) as e: raise HTTPException(422,str(e)) from e
    if not rows: raise HTTPException(422,'No usable current concentration or recoverable data.')
    return {'kind':'model_prediction','horizon_hours':horizon,'unit':'µg/m³','forecasts':rows}

from fastapi.staticfiles import StaticFiles
from .platform import router,STATIC
app.include_router(router)
app.mount('/dashboard',StaticFiles(directory=STATIC,html=True),name='dashboard')
from .hyderabad import router as hyd_router
app.include_router(hyd_router)
PORTAL=Path(__file__).parent/'portal'
app.mount('/portal',StaticFiles(directory=PORTAL,html=True),name='portal')
@app.get('/',include_in_schema=False)
def dashboard():return FileResponse(PORTAL/'index.html')
