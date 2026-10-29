"""Development-only KBANK builder; test is deliberately unsupported."""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT/'kbank/task1_session/common'
PLAN = json.loads((Path(__file__).parent/'training_plan.json').read_text())
STOP = PLAN['test_start_exclusive']
BLOCK_FEATURES = ['first_open_rel','last_close_rel','observed_range_rel','observed_close_location',
                  'partial_rv','valid_pair_fraction','log_observed_volume_sum','log_observed_volume_mean',
                  'observed_last15_volume_share','coverage','longest_gap_fraction','endpoint_freshness']
CHANNELS = ['open_rel','high_rel','low_rel','close_rel','log_volume','observed','volume_observed','age_over_5','position']

def _audit_firewall(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes)):
        value=args[0].decode(errors='replace') if isinstance(args[0],bytes) else args[0]
        if 'sealed_test' in value.replace('\\','/').split('/'):
            raise PermissionError('Development firewall forbids sealed_test access')

sys.addaudithook(_audit_firewall)

def development_csv(path):
    """Never numeric-convert test rows and never open sealed label paths."""
    path=Path(path)
    if 'sealed_test' in path.parts:
        raise PermissionError('Test files are forbidden in development runtime')
    rows=[]
    with path.open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            date=r.get('target_date',r.get('datetime','')[:10])
            if date >= STOP:
                continue
            rows.append(r)
    return rows

def read_raw(iv):
    path=ROOT/f'data/KBANK_{iv}.csv'
    records=[]
    with path.open(encoding='utf-8',newline='') as f:
        for line,r in enumerate(csv.DictReader(f),2):
            if r['datetime'][:10] >= STOP:
                continue
            records.append([r['datetime']]+[float(r[k]) for k in ['open','high','low','close','volume']]+[line])
    df=pd.DataFrame(records,columns=['datetime','open','high','low','close','volume','source_line'])
    df.index=pd.DatetimeIndex(pd.to_datetime(df.pop('datetime'))).tz_convert('Asia/Bangkok')
    assert df.index.is_unique and df.index.is_monotonic_increasing
    assert np.isfinite(df.to_numpy()).all()
    return df

def ts(date,hm):
    return pd.Timestamp(f'{date} {hm}',tz='Asia/Bangkok')

def endpoint(raw,date,kind,iv):
    minutes=1 if iv=='1m' else 5
    sub=raw[raw.index.date==pd.Timestamp(date).date()]
    if kind in ['morning','continuous']:
        lo,hi=('09:55','12:30') if kind=='morning' else ('13:55','16:30')
        sub=sub[(sub.index>=ts(date,lo))&(sub.index+pd.Timedelta(minutes=minutes)<=ts(date,hi))]
        expected=ts(date,hi)-pd.Timedelta(minutes=minutes)
    else:
        expected=None
    if sub.empty:
        raise ValueError('Missing actual endpoint')
    t=sub.index[-1]
    assert t==expected if expected is not None else ts(date,'16:35')<=t<ts(date,'16:40')
    return float(sub.iloc[-1].close),t,int(sub.iloc[-1].source_line)

def block(raw,date,name,iv,policy):
    minutes=1 if iv=='1m' else 5
    lo,hi=('15:30','16:30') if name=='P' else ('11:30','12:30')
    start,end=ts(date,lo),ts(date,hi)
    grid=pd.date_range(start,end,freq=f'{minutes}min',inclusive='left')
    valid=raw[(raw.index>=start)&(raw.index+pd.Timedelta(minutes=minutes)<=end)]
    assert not len(valid.index.difference(grid))
    a=valid.reindex(grid)[['open','high','low','close','volume']].to_numpy(float)
    mask=np.isfinite(a[:,3])
    longest=run=0
    for yes in mask:
        run=0 if yes else run+minutes
        longest=max(longest,run)
    assert mask[0] and mask[-1]
    if policy=='A_strict':
        assert mask.all()
    else:
        assert (~mask).sum()*minutes<=5 and longest<=5
    filled=a.copy(); age=np.zeros(len(a)); previous=None; missing_age=0
    for i in range(len(a)):
        if mask[i]:
            previous=a[i,3]; missing_age=0
        else:
            assert previous is not None
            missing_age+=minutes
            filled[i,:4]=previous
            filled[i,4]=np.nan
        age[i]=missing_age
    return dict(raw=a,filled=filled,mask=mask,age=age,minutes=minutes,
                longest=longest,start=start,end=end,grid=grid)

def describe_block(b,base):
    a=b['raw']; m=b['mask']; obs=a[m]; close=obs[-1,3]; lo=obs[:,2].min(); hi=obs[:,1].max()
    pairs=m[1:]&m[:-1]
    returns=np.log(a[1:,3]/a[:-1,3])
    vol=obs[:,4]; denom=vol.sum(); tail=m & (np.arange(len(m))>=len(m)-15//b['minutes'])
    return np.array([(a[0,0]/base-1)*1e4,(close/base-1)*1e4,(hi-lo)/base*1e4,
                     (close-lo)/(hi-lo) if hi>lo else 0.5,
                     np.sqrt(np.sum(returns[pairs]**2))*1e4 if pairs.any() else np.nan,
                     pairs.mean(),np.log1p(denom),np.log1p(vol.mean()),
                     a[tail,4].sum()/denom if denom>0 else np.nan,
                     m.mean(),b['longest']/60,1.0],dtype=float)

def sequence(b,base):
    prices=(b['filled'][:,:4]/base-1)*1e4
    v=np.log1p(b['filled'][:,4])
    m=b['mask'].astype(float)
    return np.column_stack([prices,v,m,m,b['age']/5,np.linspace(0,1,len(m))]).astype(np.float32)

class Builder:
    def __init__(self):
        self.raw={iv:read_raw(iv) for iv in ['1m','5m']}
        self.review={(r['target_date'],r['round'],r['interval']):r for r in development_csv(COMMON/'review_rows.csv')}
        self.elig=development_csv(COMMON/'gap_policy_review/policy_eligibility_train_validation.csv')
        self.access_log={'sealed_test_opened':False,'test_numeric_rows_loaded':0,'maximum_raw_date':{iv:str(df.index.max().date()) for iv,df in self.raw.items()}}
        self.metadata=[]

    def build(self,protocol,policy,iv,target,extra=False):
        rnd='morning' if target=='morning' else 'afternoon'
        entries=[r for r in self.elig if r['protocol']==protocol and r['policy']==policy and r['round']==rnd and r['data_eligible']=='True']
        result=[]
        for e in entries:
            date=e['target_date']; r=self.review[date,rnd,iv]; prev=r['previous_observed_trading_date']
            assert date<STOP and prev<date
            deadline=ts(date,'09:30' if rnd=='morning' else '13:00')
            morning,mt,ml=endpoint(self.raw[iv],date,'morning',iv)
            prior,pt,pl=endpoint(self.raw[iv],prev,'feed_day_end',iv)
            # Validate conflicts on development overlap without replacing either interval.
            other='5m' if iv=='1m' else '1m'
            for d,kind,value in [(date,'morning',morning),(prev,'feed_day_end',prior)]:
                if any(self.raw[other].index.strftime('%Y-%m-%d')==d):
                    check,_,_=endpoint(self.raw[other],d,kind,other)
                    assert np.isclose(value,check,rtol=0,atol=1e-9)
            base,base_ts=(prior,pt) if rnd=='morning' else (morning,mt)
            kind='morning' if target=='morning' else 'continuous' if target=='afternoon_continuous' else 'feed_day_end'
            price,target_ts,target_line=endpoint(self.raw[iv],date,kind,iv)
            assert base_ts<deadline<target_ts+pd.Timedelta(minutes=1 if iv=='1m' else 5)
            required=[('P',prev)] if rnd=='morning' else [('P',prev),('M',date)]
            blocks=[block(self.raw[iv],d,name,iv,policy) for name,d in required]
            assert all(b['end']<deadline for b in blocks)
            assert all((b['grid']+pd.Timedelta(minutes=b['minutes'])<=b['end']).all() for b in blocks)
            cal=np.array([np.sin(2*np.pi*pd.Timestamp(date).dayofweek/7),np.cos(2*np.pi*pd.Timestamp(date).dayofweek/7)])
            summary=np.concatenate([describe_block(b,base) for b in blocks]+[cal])
            extra_features=cal.copy()
            if extra:
                ob=[block(self.raw[other],d,name,other,policy) for name,d in required]
                supplementary=np.concatenate([describe_block(b,base) for b in ob])
                summary=np.concatenate([summary,supplementary])
                extra_features=np.concatenate([cal,supplementary])
            names=[name+'_'+f for name,_ in required for f in BLOCK_FEATURES]+['dow_sin','dow_cos']
            if extra:
                names+=['other_'+name+'_'+f for name,_ in required for f in BLOCK_FEATURES]
            result.append(dict(date=date,split=e['split'],base=base,y_price=price,y_bps=(price/base-1)*1e4,
                               dense=summary,seq=np.stack([sequence(b,base) for b in blocks]),extra=extra_features,
                               feature_names=names,meta=dict(deadline=deadline.isoformat(),base_timestamp=base_ts.isoformat(),
                               target_timestamp=target_ts.isoformat(),target_source_line=target_line,source=f'data/KBANK_{iv}.csv',
                               target_verified=False,windows=[{'block':name,'reference_date':d,'start':b['start'].isoformat(),
                               'end_exclusive':b['end'].isoformat(),'expected':len(b['mask']),'observed':int(b['mask'].sum())}
                               for (name,d),b in zip(required,blocks)])))
        for row in result:
            assert row['split'] in ['train','validation'] and row['date']<STOP
        return result

def pack(rows):
    assert rows
    return {k:np.array([r[k] for r in rows]) for k in ['date','split','base','y_price','y_bps','dense','seq','extra']}

def signature(rows,family,config=None):
    h=hashlib.sha256(family.encode())
    if config: h.update(json.dumps(config,sort_keys=True).encode())
    for r in rows:
        h.update((r['date']+r['split']).encode())
        for k in ['base','y_price','dense','seq','extra']:
            h.update(np.asarray(r[k],dtype=np.float64).tobytes())
    return h.hexdigest()

def verify_builder(out):
    builder=Builder(); report=[]
    for protocol,ivs in [('common_dates',['1m','5m']),('full_history_1m',['1m']),('full_history_5m',['5m'])]:
        for policy in PLAN['policies']:
            for target in PLAN['targets']:
                date_lists=[]
                for iv in ivs:
                    rows=builder.build(protocol,policy,iv,target)
                    dates=[(r['date'],r['split']) for r in rows]; date_lists.append(dates)
                    report.append(dict(protocol=protocol,policy=policy,interval=iv,target=target,
                                       train=sum(r['split']=='train' for r in rows),validation=sum(r['split']=='validation' for r in rows)))
                assert all(d==date_lists[0] for d in date_lists)
    # Causal gap filling: future price perturbations cannot change any earlier placeholder.
    raw=builder.raw['1m']; b=block(raw,'2026-10-12','M','1m','B_masked')
    changed=raw.copy(); after=changed.index>=ts('2026-10-12','12:10')
    changed.loc[after,['open','high','low','close']]*=1.1
    bb=block(changed,'2026-10-12','M','1m','B_masked')
    before=b['grid']<ts('2026-10-12','12:10')
    assert np.allclose(b['filled'][before,:4],bb['filled'][before,:4])
    m=b['mask']; assert np.isnan(b['filled'][~m,4]).all()
    assert b['end']==ts('2026-10-12','12:30') and ts('2026-10-12','12:30') not in b['grid']
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    doc={'passed':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'checks':['raw test date firewall','sealed_test OS open audit firewall','exact split and shared frequency cohorts','base/target real endpoints',
         'cross-frequency development price agreement','bar-end/window/deadline assertions','within-block causal fill perturbation',
         'unknown volume remains missing','no label/base imputation','no test API'], 'access':builder.access_log,'cohorts':report}
    (out/'builder_checks.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(json.dumps(doc,indent=2))
    return doc

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--verify-out',required=True)
    verify_builder(p.parse_args().verify_out)
