"""Paired, budgeted v2 experiments; does not modify v1 runtime/artifacts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import copy
import csv
import hashlib
import json
import shutil
import numpy as np
import torch
import run_development as engine
from dataset import ROOT,Builder,pack,signature,CHANNELS
from models import Preprocessor,Network,predict,rmse,seed_all
from residual_models import fit,AnchoredPreprocessor,make_model

HERE=Path(__file__).parent
SPEC=json.loads((HERE/'refinement_plan.json').read_text())
OLD=ROOT/'kbank/task1_session/runs'/SPEC['baseline_run']
OUT=ROOT/'kbank/task1_session/runs'/SPEC['run_id']
BASE_PLAN=copy.deepcopy(engine.PLAN)
PLAN=copy.deepcopy(BASE_PLAN)
PLAN.update(search_wall_seconds=SPEC['search_wall_seconds'],max_actual_seed_trials=SPEC['max_actual_seed_trials'],
            augmentation_configs=0,configs=SPEC['variants'],refinement_spec=SPEC)
engine.PLAN=PLAN
engine.fit=fit
base_provenance=engine.provenance

def load(path):return json.loads(path.read_text(encoding='utf-8'))
def read(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def provenance(out):
    p=base_provenance(out)
    dest=out/'source_snapshot/refinement'; dest.mkdir()
    for f in HERE.iterdir():
        if f.is_file() and f.suffix in ['.py','.json','.md']:
            shutil.copyfile(f,dest/f.name)
    p['refinement_source_hashes']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.iterdir()}
    p['baseline_run']=SPEC['baseline_run'];p['validation_reused_not_independent']=True
    engine.dump(out/'provenance.json',p)
    return p

engine.provenance=provenance

def configs(old):
    baseline=old['selected_config']
    return [dict(id=v['id'],width=baseline['width'] if isinstance(v['width'],str) else v['width'],
                 learning_rate=baseline['learning_rate'],weight_decay=baseline['weight_decay'],
                 output_penalty=v['output_penalty']) for v in SPEC['variants']]

def preflight():
    assert not (OUT/'preflight_checks.json').exists()
    audit=load(OUT/'old_audit.json');assert audit['gate_v2_correct'] and audit['target_roundtrip_passed']
    b=Builder();rows=b.build('common_dates','B_masked','1m','morning')
    tr=pack([r for r in rows if r['split']=='train']);va=pack([r for r in rows if r['split']=='validation'])
    p=AnchoredPreprocessor().fit(tr);x=p.transform(tr)
    baseline=next(c for c in load(OLD/'all_cases.json') if c['id']=='common_dates__B_masked__morning__1m__MLP')
    for family in ['MLP','CNN1D']:
        for cfg in configs(baseline):
            seed_all(0);m=make_model(tr,x,family,cfg)
            with torch.no_grad():out=m(x).numpy()
            assert np.all(out==0) and np.array_equal(p.prices(out,tr['base']),tr['base'])
            m1,p1,info=fit(tr,family,cfg,0,{**PLAN,'fixed_epochs_small_data':1})
            assert info['epochs']==1 and np.isfinite(predict(m1,p1,va)).all()
    state=json.dumps(p.stats,sort_keys=True);p.transform(va);assert state==json.dumps(p.stats,sort_keys=True)
    z=tr['y_bps']/p.stats['target']['scale'];assert np.allclose(p.prices(z,tr['base']),tr['y_price'],rtol=0,atol=1e-10)
    # Unchanged gate: deliberately fail one seed in a half; do not promote from ensemble alone.
    y=np.array([100.,101.,99.,102.]);base=y-2
    candidate={'validation_rmse':0.,'naive_validation_rmse':2.,'seed_validation_scores':[1.,1.,1.],
        '_rows':[dict(split='validation',date=f'2026-10-{i+12:02}',y_price=y[i],base=base[i]) for i in range(4)],
        '_chosen':dict(validation_prediction=y,seeds=[dict(seed=i,pred_validation=y+np.array([0,0,0,5 if i==0 else 0])) for i in range(3)])}
    assert not engine.Search.stability(None,candidate)['conservative_promotion_gate']
    candidate['_chosen']['seeds']=[dict(seed=i,pred_validation=y) for i in range(3)]
    assert engine.Search.stability(None,candidate)['conservative_promotion_gate']
    small=dict(candidate, _rows=candidate['_rows'][:3], _chosen=dict(validation_prediction=y[:3],seeds=[dict(seed=i,pred_validation=y[:3]) for i in range(3)]))
    assert not engine.Search.stability(None,small)['conservative_promotion_gate']
    result=dict(passed=True,initial_price_equals_naive_for_all_variants_and_families=True,
        zero_centered_return_roundtrip=True,train_only_preprocessing=True,one_step_finite=True,
        unchanged_gate_synthetic_fail_pass_and_too_few_days_checked=True,test_opened=False,
        model_search_started=False,smoke_fit_epochs=1,source_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob('*.py')})
    engine.dump(OUT/'preflight_checks.json',result);print(json.dumps(result,indent=2))

class RefinementSearch(engine.Search):
    def __init__(self,out):
        super().__init__(out)
        self.original=load(OLD/'all_cases.json');self.old_by_id={c['id']:c for c in self.original}
        self.predeclared_config_map={c['id']:configs(c) for c in self.original if c['status']=='COMPLETE'}
        engine.dump(out/'case_config_plan_before_fit.json',self.predeclared_config_map)
        engine.dump(out/'refinement_spec_before_fit.json',SPEC)

    def primary(self):
        for old in self.original:
            case={k:old[k] for k in ['id','protocol','policy','target','interval','family','train_days','validation_days']}
            case['source_run']=SPEC['run_id']
            rows=self.builder.build(case['protocol'],case['policy'],case['interval'],case['target'])
            nt=sum(r['split']=='train' for r in rows);nv=sum(r['split']=='validation' for r in rows)
            assert (nt,nv)==(case['train_days'],case['validation_days'])
            if old['status']!='COMPLETE':
                case.update(status='SKIPPED',reason=old.get('reason','no validation'));self.cases.append(case);continue
            actual=pack(rows)
            with np.load(OLD/'cases'/old.get('alias_of',old['id'])/'development_dataset.npz',allow_pickle=False) as data:
                assert actual['date'].tolist()==data['date'].tolist() and actual['split'].tolist()==data['split'].tolist()
                for k in ['base','y_price','y_bps','dense','seq','extra']:
                    assert np.allclose(actual[k],data[k],equal_nan=True,rtol=0,atol=1e-8),(case['id'],k)
            choices=self.predeclared_config_map[case['id']]
            key=signature(rows,case['family']+'|'+case['target'],choices)
            if key in self.cache:
                prior=self.cache[key]
                for k,v in prior.items():
                    if k not in ['id','protocol','policy','target','interval','family']:case[k]=v
                case['alias_of']=prior['id']
                for r in list(self.trials):
                    if r['case_id']==prior['id']:
                        self.trials.append(dict(r,case_id=case['id'],protocol=case['protocol'],policy=case['policy'],reused_byte_identical_cohort=True))
                self.cases.append(case);self.log('case_alias',case=case['id'],alias=prior['id']);continue
            choice=self.evaluate(case,rows,choices)
            if choice is None:case.update(status='INCOMPLETE',reason='predeclared budget exhausted')
            else:self.cache[key]=case
            self.cases.append(case)

    def old_case(self,new):
        old=dict(self.old_by_id[new['id']]);rows=new['_rows'];seeds=[]
        for seed,artifact in enumerate(old['artifacts']):
            daily=read(OLD/artifact/'daily_predictions.csv');mapping={r['date']:r for r in daily}
            preds={part:np.array([float(mapping[r['date']]['predicted_price']) for r in rows if r['split']==part]) for part in ['train','validation']}
            seeds.append(dict(seed=seed,pred_train=preds['train'],pred_validation=preds['validation']))
        old['_rows']=rows;old['_chosen']=dict(seeds=seeds,validation_prediction=np.mean([s['pred_validation'] for s in seeds],axis=0))
        old['source_run']=SPEC['baseline_run'];old['source_uncommitted_at_training']=True
        return old

    def comparisons(self):
        result=[]
        for case in self.cases:
            if case['status']!='COMPLETE':continue
            old=self.old_by_id[case['id']]
            for variant in SPEC['variants']:
                records=[r for r in self.trials if r['case_id']==case['id'] and r['config_id']==variant['id']]
                if len(records)!=3:continue
                parts={}
                for part in ['train','validation']:
                    curves=[]
                    for r in sorted(records,key=lambda r:r['seed']):
                        daily=[x for x in read(self.out/r['artifact']/'daily_predictions.csv') if x['split']==part]
                        curves.append(np.array([float(x['predicted_price']) for x in daily]))
                    y=np.array([float(x['target_price']) for x in daily]);base=np.array([float(x['naive_price']) for x in daily])
                    parts[part]=rmse(y,np.mean(curves,axis=0))
                result.append(dict(protocol=case['protocol'],policy=case['policy'],target=case['target'],interval=case['interval'],family=case['family'],variant=variant['id'],
                    train_days=case['train_days'],validation_days=case['validation_days'],old_train_rmse=old['train_rmse'],new_train_rmse=parts['train'],
                    old_validation_rmse=old['validation_rmse'],new_validation_rmse=parts['validation'],naive_train_rmse=old['naive_train_rmse'],naive_validation_rmse=old['naive_validation_rmse'],
                    change_rmse=parts['validation']-old['validation_rmse'],improvement_vs_old_pct=100*(1-parts['validation']/old['validation_rmse']),
                    improvement_vs_naive_pct=100*(1-parts['validation']/old['naive_validation_rmse']),
                    seed_scores=json.dumps([r['validation_rmse'] for r in sorted(records,key=lambda r:r['seed'])]),
                    seed_std=float(np.std([r['validation_rmse'] for r in records])),
                    old_seed_std=old['seed_validation_std'],selected_within_v2=case['selected_config']['id']==variant['id'],
                    paired_same_dates_features_base_labels=True,validation_reused=True))
        engine.csvwrite(self.out/'before_after_all_variants.csv',result)
        return result

    def augment_and_lock(self):
        self.before_after=self.comparisons();groups={}
        for case in self.cases:
            if case['status']=='COMPLETE':
                key=tuple(case[k] for k in ['protocol','policy','target'])
                groups.setdefault(key,[]).extend([case,self.old_case(case)])
        locks=[]
        for (protocol,policy,target),group in groups.items():
            best=min(group,key=lambda c:(c['validation_rmse'],c['seed_validation_std'],c['source_run'],c['id']))
            evidence=self.stability(best);oldbest=min((c for c in group if c['source_run']==SPEC['baseline_run']),key=lambda c:c['validation_rmse'])
            recommended='NEURAL_EXPLORATORY_CANDIDATE' if evidence['conservative_promotion_gate'] else 'NAIVE'
            locks.append(dict(protocol=protocol,policy=policy,target_definition=target,recommendation=recommended,
                family=best['family'],interval=best['interval'],diagnostic_source_run=best['source_run'],best_neural_diagnostic=best['id'],
                selected_config=best['selected_config'],configuration=best['selected_config'],
                train_days=best['train_days'],validation_days=best['validation_days'],train_rmse=best['train_rmse'],
                validation_rmse=best['validation_rmse'],naive_validation_rmse=best['naive_validation_rmse'],
                old_track_best_validation_rmse=oldbest['validation_rmse'],
                per_seed_validation_rmse=best['seed_validation_scores'],seed_std=best['seed_validation_std'],
                seeds=[0,1,2],seed_aggregation=PLAN['seed_aggregation'],model_artifact_root='kbank/task1_session/runs/'+best['source_run'],
                model_artifacts=best['artifacts'],evidence=evidence,gate_unchanged=True,
                checkpoint_commit=self.prov['commit'],source_uncommitted=True,test_evaluated=False,
                validation_reused_not_independent_evidence=True,target_definition_selected_by_score=False,
                train_validation_refit_performed=False,features_unchanged=True,supplementary_features=False,
                final_test_ready_technically=False))
        engine.dump(self.out/'configuration_lock_refinement_v1.json',dict(run_id=SPEC['run_id'],plan=SPEC,
            candidates=locks,test_opened=False,validation_reused_not_independent_evidence=True))
        engine.dump(self.out/'locked_candidates.json',locks)
        engine.dump(self.out/'supplementary_comparisons.json',dict(status='NOT_RUN',reason='Predeclared no augmentation or stacking'))
        return locks

    def finish(self,locks):
        super().finish(locks)
        audit=load(self.out/'old_audit.json')
        assert all(hashlib.sha256((OLD/p).read_bytes()).hexdigest()==h for p,h in audit['old_artifact_hashes'].items())
        engine.dump(self.out/'old_artifacts_preserved.json',dict(passed=True,files_checked=len(audit['old_artifact_hashes']),test_opened=False))

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');args=p.parse_args()
    if args.preflight:preflight();return
    assert load(OUT/'preflight_checks.json')['passed']
    assert not (OUT/'provenance.json').exists(), 'Never overwrite a previous run'
    search=RefinementSearch(OUT)
    try:
        search.baselines();search.primary();locks=search.augment_and_lock();search.finish(locks)
    except Exception as exc:
        engine.csvwrite(OUT/'partial_trials.csv',search.trials)
        engine.dump(OUT/'failure.json',dict(error=repr(exc),test_opened=False));raise

if __name__=='__main__':main()
