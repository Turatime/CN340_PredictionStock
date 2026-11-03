"""Pre-training checks for causality, scaling scope and representation consistency."""
from pathlib import Path
import json
import numpy as np
import torch
from dataset import Builder, pack, sequence, ROOT, verify_builder
from models import Preprocessor, Network, seed_all

def main():
    out=ROOT/'kbank/task1_session/runs/builder_verification_v2'
    verify_builder(out)
    b=Builder()
    rows=b.build('common_dates','B_masked','1m','morning')
    original=np.stack([r['dense'] for r in rows])
    # Morning features may not depend on target-day intraday prices.
    date='2026-10-14'; ix=b.raw['1m'].index.strftime('%Y-%m-%d')==date
    b.raw['1m'].loc[ix,['open','high','low','close']]*=1.01
    # Only inspect the previous-input window for this target; disable the unrelated cross-frequency QC conflict
    # by changing both feeds equally. Target labels change, but its input must stay identical.
    jx=b.raw['5m'].index.strftime('%Y-%m-%d')==date
    b.raw['5m'].loc[jx,['open','high','low','close']]*=1.01
    updated=b.build('common_dates','B_masked','1m','morning')
    i=[r['date'] for r in rows].index(date)
    assert np.allclose(original[i],updated[i]['dense'],equal_nan=True)
    b=Builder(); rows=b.build('common_dates','B_masked','1m','afternoon_continuous')
    train=pack([r for r in rows if r['split']=='train']); val=pack([r for r in rows if r['split']=='validation'])
    prep=Preprocessor().fit(train); saved=json.dumps(prep.stats,sort_keys=True)
    modified={k:v.copy() for k,v in val.items()}; modified['dense'][:]*=100; modified['y_bps'][:]+=5000
    prep.transform(modified)
    assert json.dumps(prep.stats,sort_keys=True)==saved
    assert set(prep.stats['fit_dates']).isdisjoint(set(val['date']))
    x=prep.transform(val); changed_y={k:v.copy() for k,v in val.items()}; changed_y['y_bps'][:]+=10000
    for family in ['MLP','CNN1D']:
        seed_all(0); model=Network(family,4,x['dense'].shape[1],val['seq'].shape[1:],x['extra'].shape[1])
        with torch.no_grad():
            assert torch.equal(model(x),model(prep.transform(changed_y)))
    unknown=x['seq'][:,:,:,6]==0
    assert torch.all(x['seq'][:,:,:,4][unknown]==0)
    for target in ['morning','afternoon_continuous','afternoon_feed_day_end']:
        a=b.build('common_dates','B_masked','1m',target)
        z=b.build('common_dates','B_masked','1m',target,extra=True)
        assert [(r['date'],r['base'],r['y_price']) for r in a]==[(r['date'],r['base'],r['y_price']) for r in z]
    result=dict(passed=True,checks=['morning input invariant to target-day price perturbation',
        'preprocessing fit dates only train','validation transform cannot mutate fitted statistics',
        'model predictions invariant to changed validation labels','unknown volume neutral placeholder carries zero mask',
        'supplementary/control cohorts have identical dates/base/targets'],test_opened=False,model_fit_performed=False)
    (out/'runtime_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
