"""Optional multi-model experiments. All splits are chronological and horizon-purged."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from sklearn.metrics import precision_score,recall_score,f1_score,average_precision_score
from .core import normalize,features,split_masks,calibrate,score,weights_from_errors,FEATURES,HORIZONS

POLLUTANTS=('pm25','pm10','no2','so2','co','o3','nh3','pb')
SEQ=[f'seq_{i}' for i in range(23,-1,-1)]
COLS=FEATURES+SEQ

def prepare(frame,pollutant='pm25'):
    f=frame.copy()
    if pollutant not in f: raise ValueError('Missing pollutant '+pollutant)
    f['pm25']=f[pollutant]
    d=features(normalize(f)); g=d.groupby('station').current
    for i in range(23,-1,-1): d[f'seq_{i}']=g.shift(i)
    return d

def array(d,a): return d[COLS].fillna(a['median']).fillna(0).to_numpy(dtype=np.float32)

def network(kind,n):
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.rnn=(nn.LSTM if kind=='lstm' else nn.GRU)(1,16,batch_first=True);self.head=nn.Sequential(nn.Linear(16+n-24,32),nn.ReLU(),nn.Linear(32,1))
        def forward(self,x):
            _,h=self.rnn(x[:,-24:].unsqueeze(-1)); h=h[0] if kind=='lstm' else h
            return self.head(torch.cat([h[-1],x[:,:-24]],dim=1)).squeeze(-1)
    return Net()

def train_rnn(kind,x,y,seed,epochs):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(2)
    mu=x.mean(0); sd=x.std(0).clip(1e-5); ym=float(y.mean()); ys=max(float(y.std()),1e-5)
    # Use one normalization for the entire pollutant history sequence.
    mu[-24:]=x[:,-24:].mean(); sd[-24:]=max(float(x[:,-24:].std()),1e-5)
    net=network(kind,x.shape[1]); opt=torch.optim.Adam(net.parameters(),lr=.003); loss=torch.nn.MSELoss(); rng=np.random.default_rng(seed); history=[]
    xx=torch.tensor((x-mu)/sd); yy=torch.tensor((y-ym)/ys,dtype=torch.float32)
    for ep in range(epochs):
        print(f"  {kind.upper()} epoch {ep+1}/{epochs}",flush=True)
        net.train(); total=0
        for inds in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
            opt.zero_grad(); l=loss(net(xx[inds]),yy[inds]);l.backward();opt.step();total+=float(l.detach())*len(inds)
        history.append(total/len(x))
    return {'kind':kind,'state':{k:v.detach().numpy() for k,v in net.state_dict().items()},'mu':mu,'sd':sd,'ym':ym,'ys':ys,'loss':history}

def rnn_predict(m,x):
    import torch
    torch.set_num_threads(2); net=network(m['kind'],x.shape[1]); net.load_state_dict({k:torch.tensor(v) for k,v in m['state'].items()});net.eval()
    with torch.no_grad(): return np.concatenate([net(torch.tensor((b-m['mu'])/m['sd'])).numpy() for b in np.array_split(x,max(1,int(np.ceil(len(x)/1024))))])*m['ys']+m['ym']

def predict_all(d,a):
    x=array(d,a); p=[d.current.to_numpy()]
    for n in a['names'][1:]:
        m=a['models'][n]; p.append(rnn_predict(m,x) if n in ('lstm','gru') else m.predict(x))
    return np.maximum(0,np.column_stack(p))

def regime(d,a):
    return np.where(d.availability<.9,'degraded',np.where(d.std_24.fillna(0)>a['volatility'],'volatile',np.where(d.wind_speed.fillna(np.inf)<a['wind_threshold'],'low_wind','normal')))

def blend(d,p,a):
    w=np.array([a['weights'].get(r,a['weights']['global']) for r in regime(d,a)]);return (w*p).sum(1),w

def train(frame,out,horizons=HORIZONS,pollutants=('pm25',),models=('random_forest','xgboost','lstm','gru'),seed=42,epochs=5,max_train=80000):
    out=Path(out);out.mkdir(parents=True,exist_ok=True); metrics=[];preds=[];spikes=[];losses=[]
    for pollutant in pollutants:
        if pollutant not in POLLUTANTS: raise ValueError('Unsupported pollutant')
        d=prepare(frame,pollutant)
        for h in horizons:
            if h not in range(1,49): raise ValueError('Horizon must be 1–48')
            y=d.groupby('station').pm25.shift(-h);good=y.notna()&d.current.notna(); tr,va,ca,te=[d.loc[m&good].copy() for m in split_masks(d,h)]
            if min(map(len,(tr,va,ca,te)))<20: raise ValueError('Insufficient split rows')
            # Train-only sampling keeps laptop use bounded.
            if len(tr)>max_train: tr=tr.sample(max_train,random_state=seed).sort_index()
            a={'names':['persistence',*models],'models':{},'median':tr[COLS].median(),'horizon':h,'pollutant':pollutant,'stations':sorted(d.station.unique()),'volatility':float(tr.std_24.median()),'wind_threshold':float(tr.wind_speed.median())}
            x=array(tr,a); yy=y.loc[tr.index].to_numpy(dtype=np.float32)
            for n in models:
                print(f"Training {pollutant} +{h}h: {n}",flush=True)
                if n=='random_forest': m=RandomForestRegressor(n_estimators=50,max_depth=14,min_samples_leaf=5,n_jobs=2,random_state=seed).fit(x,yy)
                elif n=='xgboost':
                    from xgboost import XGBRegressor
                    m=XGBRegressor(n_estimators=80,max_depth=5,learning_rate=.08,n_jobs=2,random_state=seed).fit(x,yy)
                elif n in ('lstm','gru'):
                    m=train_rnn(n,x,yy,seed,epochs);losses.extend({'pollutant':pollutant,'horizon':h,'model':n,'epoch':i+1,'training_loss_scaled':v} for i,v in enumerate(m['loss']))
                else: raise ValueError('Unknown model '+n)
                a['models'][n]=m
            p=predict_all(va,a); v=y.loc[va.index].to_numpy();a['weights']={'global':weights_from_errors(v,p)}
            for r in np.unique(regime(va,a)):
                mask=regime(va,a)==r
                if mask.sum()>=30:a['weights'][r]=weights_from_errors(v[mask],p[mask])
            c,_=blend(ca,predict_all(ca,a),a);a['radius']=calibrate(np.abs(y.loc[ca.index].to_numpy()-c))
            start=time.perf_counter();p=predict_all(te,a);ap,w=blend(te,p,a);elapsed=time.perf_counter()-start;yt=y.loc[te.index].to_numpy();lo=np.maximum(0,ap-a['radius']);hi=ap+a['radius']
            for n,z in list(zip(a['names'],p.T))+[('fixed_equal',p.mean(1)),('adaptive',ap)]:
                result={'pollutant':pollutant,'horizon':h,'model':n,**score(yt,z)}
                if n=='adaptive':result.update(coverage=float(((yt>=lo)&(yt<=hi)).mean()),interval_width=float((hi-lo).mean()),batch_ms=elapsed*1000)
                metrics.append(result)
            for s,g in te.groupby('station'):
                ix=te.index.get_indexer(g.index);metrics.append({'pollutant':pollutant,'horizon':h,'model':'adaptive','station':s,**score(yt[ix],ap[ix])})
            q=te[['timestamp','station','availability','estimated']].copy();q['pollutant']=pollutant;q['horizon']=h;q['actual']=yt;q['predicted']=ap;q['lower']=lo;q['upper']=hi
            for i,n in enumerate(a['names']):q[n+'_weight']=w[:,i]
            preds.append(q)
            # Spike: future endpoint above train-only 90th percentile and >=25% rise, with 10 µg/m³ minimum rise for PM2.5.
            if pollutant=='pm25':
                a['spike_threshold']=float(np.quantile(yy,.9)); label=lambda dd,z: ((z>=a['spike_threshold'])&(z-dd.current.to_numpy()>=np.maximum(10,.25*dd.current.to_numpy()))).astype(int)
                labels=label(tr,yy)
                if len(np.unique(labels))==2:
                    a['spike']=RandomForestClassifier(n_estimators=60,min_samples_leaf=5,class_weight='balanced',n_jobs=2,random_state=seed).fit(x,labels)
                    true=label(te,yt);prob=a['spike'].predict_proba(array(te,a))[:,1];pred=prob>=.5;neg=true==0
                    spikes.append({'horizon':h,'precision':precision_score(true,pred,zero_division=0),'recall':recall_score(true,pred,zero_division=0),'f1':f1_score(true,pred,zero_division=0),'pr_auc_average_precision':average_precision_score(true,prob) if true.sum() else None,'false_alarm_rate':float(pred[neg].mean()) if neg.any() else None,'nominal_lead_hours':h,'positive_test_events':int(true.sum())})
            joblib.dump(a,out/f'advanced_{pollutant}_{h}.joblib')
    pd.DataFrame(metrics).to_csv(out/'advanced_metrics.csv',index=False);pd.concat(preds).to_csv(out/'advanced_predictions.csv',index=False);pd.DataFrame(spikes,columns=['horizon','precision','recall','f1','pr_auc_average_precision','false_alarm_rate','nominal_lead_hours','positive_test_events']).to_csv(out/'spike_metrics.csv',index=False);pd.DataFrame(losses,columns=['pollutant','horizon','model','epoch','training_loss_scaled']).to_csv(out/'losses.csv',index=False)
    (out/'advanced_manifest.json').write_text(json.dumps({'seed':seed,'pollutants':list(pollutants),'horizons':list(horizons),'models':['persistence',*models],'epochs':epochs,'max_train':max_train,'split':'55/15/15/15 horizon purged','units':'µg/m³ except CO mg/m³','source':'user-supplied historical dataset','first_timestamp':str(d.timestamp.min()),'last_timestamp':str(d.timestamp.max())},indent=2))
    return metrics

def latest(frame,a):
    d=prepare(frame,a['pollutant']);
    if d.timestamp.nunique()<25: raise ValueError('Need at least 25 hourly slots')
    if not set(d.station).issubset(a['stations']): raise ValueError('Unseen stations: train on this geographical network first')
    d=d[(d.timestamp==d.timestamp.max())&d.current.notna()];return d

def infer(frame,a,explain=False):
    d=latest(frame,a)
    if d.empty: raise ValueError('No available or recoverable reading')
    p=predict_all(d,a);z,w=blend(d,p,a);rows=[]
    for i,(_,r) in enumerate(d.iterrows()):
        row={'station':r.station,'origin':str(r.timestamp),'target_timestamp':str(r.timestamp+pd.Timedelta(hours=a['horizon'])),'pollutant':a['pollutant'],'prediction':float(z[i]),'lower':float(max(0,z[i]-a['radius'])),'upper':float(z[i]+a['radius']),'regime':str(regime(d,a)[i]),'weights':dict(zip(a['names'],map(float,w[i]))),'individual':dict(zip(a['names'],map(float,p[i]))),'availability':float(r.availability),'estimated_current':bool(r.estimated),'kind':'model_prediction'}
        if 'spike' in a:row['spike_probability']=float(a['spike'].predict_proba(array(d.iloc[[i]],a))[0,1]);row['spike_threshold']=a['spike_threshold']
        if explain:
            import shap
            name=next((n for n in ('random_forest','xgboost') if n in a['models']),None)
            if not name:raise ValueError('No tree model available for SHAP')
            ex=shap.TreeExplainer(a['models'][name]);val=ex(array(d.iloc[[i]],a));row['explanation']={'model':name,'base':float(np.ravel(val.base_values)[0]),'contributions':dict(zip(COLS,map(float,val.values[0]))),'note':'Individual tree prediction, not causal or ensemble attribution.'}
        rows.append(row)
    return rows
