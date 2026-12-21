"""One-time Hyderabad-only setup; no uploaded files or foreign-city datasets needed."""
import argparse,json,hashlib,os
from pathlib import Path
import pandas as pd
from . import hyd_history as h
from .hyd_sources import RESOURCES

def valid_archive(path):
    d=h.normalize(pd.read_csv(path));known={r['station'].casefold() for r in RESOURCES}
    if not set(d.station.str.casefold()).issubset(known):raise ValueError('Archive has unrecognized Hyderabad station names; not reused')
    local=d.timestamp.dt.tz_convert('Asia/Kolkata')
    if not local.dt.year.between(2017,2023).all():raise ValueError('Archive is outside the verified 2017–2023 source period')
    return d

def setup(out=None,previous=None,refresh=False,max_train=20000):
    out=Path(out or h.DATA);out.mkdir(parents=True,exist_ok=True)
    previous=Path(previous or Path.home()/'Downloads'/'airsense-ai-v3'/'data'/'hyderabad')
    p=out/'hourly_aqi.csv';d=None
    if not refresh:
        for candidate in [p,previous/'hourly_aqi.csv']:
            if candidate.is_file():
                try:
                    d=valid_archive(candidate);print('Reusing Hyderabad archive:',candidate,flush=True);break
                except (ValueError,OSError) as e:print('Skipped invalid cache:',e,flush=True)
    if d is None:
        h.download(out,previous);h.prepare(out);d=valid_archive(p)
    d.to_csv(p,index=False)
    report=h.archive_analysis(out);(out/'analysis.json').write_text(json.dumps(report,indent=2));print(f"Hyderabad: {report['rows']:,} records, {len(report['stations'])} stations",flush=True)
    digest=hashlib.sha256(p.read_bytes()).hexdigest();state=out/'training_state.json';spec={'sha256':digest,'max_train':max_train,'model_version':4}
    if state.exists() and json.loads(state.read_text())==spec and all((out/f'aqi_{x}.joblib').exists() for x in h.HORIZONS) and (out/'metrics.csv').exists() and (out/'predictions.csv').exists():
        print('Existing Hyderabad models match dataset; no retraining.',flush=True)
    else:
        h.train(out,max_train=max_train);state.write_text(json.dumps(spec,indent=2))
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true');p.add_argument('--max-train',type=int,default=20000);a=p.parse_args()
    try:setup(refresh=a.refresh,max_train=a.max_train)
    except (ValueError,OSError) as e:raise SystemExit(str(e)) from None
if __name__=='__main__':main()
