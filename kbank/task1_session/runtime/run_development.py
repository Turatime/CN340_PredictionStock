"""Budgeted train/validation search. No final-test entry point exists here."""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import numpy as np
import torch

from dataset import Builder, PLAN, ROOT, COMMON, pack, signature, BLOCK_FEATURES, CHANNELS
from models import fit, predict, rmse, subset

def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+'\n',encoding='utf-8')

def csvwrite(path,rows):
    if not rows: return
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True,encoding='utf-8').strip()

def provenance(out):
    src=Path(__file__).parent; snapshots=out/'source_snapshot'; snapshots.mkdir()
    hashes={}
    for p in src.iterdir():
        if p.suffix in ['.py','.json','.md','.txt'] and p.is_file():
            shutil.copyfile(p,snapshots/p.name); hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    status=git('status','--porcelain=v1','--untracked-files=all','--','kbank/task1_session')
    prov=dict(commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
              scoped_dirty_or_untracked=bool(status),scoped_status=status,
              tracked_diff=git('diff','HEAD','--','kbank/task1_session'),
              source_hashes=hashes,python=sys.version,torch=torch.__version__,numpy=np.__version__,
              platform=platform.platform(),processor=platform.processor(),plan_sha256=hashes['training_plan.json'],
              sealed_test_opened=False,test_evaluated=False)
    assert prov['branch']=='feat/kbank-task1-session'
    dump(out/'provenance.json',prov)
    return prov

def predictions(path,parts,preds,seed=None):
    records=[]
    for part,data in parts.items():
        for i,date in enumerate(data['date']):
            records.append(dict(date=str(date),split=part,seed=seed if seed is not None else 'mean_0_1_2',
                                base_price=float(data['base'][i]),target_price=float(data['y_price'][i]),
                                naive_price=float(data['base'][i]),predicted_price=float(preds[part][i])))
    csvwrite(path,records)

class Search:
    def __init__(self,out):
        self.out=out; self.prov=provenance(out); self.builder=Builder(); self.started=time.monotonic()
        self.trials=[]; self.cases=[]; self.cache={}; self.actual_trials=0; self.fit_calls=0; self.budget_exhausted=False
        torch.set_num_threads(PLAN['cpu_threads'])
        torch.set_num_interop_threads(1)
        self.progress=(out/'progress.jsonl').open('a',encoding='utf-8')
        dump(out/'training_plan.json',PLAN)

    def log(self,event,**kwargs):
        r=dict(event=event,elapsed_seconds=round(time.monotonic()-self.started,3))
        r.update(kwargs)
        self.progress.write(json.dumps(r,default=str)+'\n'); self.progress.flush()
        print(json.dumps(r,default=str),flush=True)

    def budget(self):
        okay=time.monotonic()-self.started<PLAN['search_wall_seconds'] and self.actual_trials<PLAN['max_actual_seed_trials']
        if not okay: self.budget_exhausted=True
        return okay

    def score_seed(self,train,val,family,config,seed,path,rows,cv=True):
        if not self.budget(): return None
        self.actual_trials+=1; path.mkdir(parents=True,exist_ok=False); start=time.monotonic()
        fold_scores=[]
        if cv and len(train['date'])>=PLAN['cv_min_train_days']:
            for index,fold in enumerate(PLAN['cv_folds']):
                n,m=fold['fit_days'],fold['validation_days']
                a,b=subset(train,slice(0,n)),subset(train,slice(n,n+m))
                assert max(a['date'])<min(b['date']) and len(b['date'])==m
                net,prep,details=fit(a,family,config,seed,PLAN); self.fit_calls+=1
                pred=predict(net,prep,b); tr_pred=predict(net,prep,a)
                fold_dir=path/f'fold_{index}'; fold_dir.mkdir()
                torch.save(net.state_dict(),fold_dir/'model.pt'); dump(fold_dir/'preprocessing.json',prep.stats)
                score=dict(fold=index,fit_dates=a['date'].tolist(),validation_dates=b['date'].tolist(),
                           rmse=rmse(b['y_price'],pred),naive_rmse=rmse(b['y_price'],b['base']),details=details)
                dump(fold_dir/'fit.json',score)
                predictions(fold_dir/'daily_predictions.csv',{'fold_train':a,'fold_validation':b},
                            {'fold_train':tr_pred,'fold_validation':pred},seed)
                fold_scores.append(score)
        net,prep,details=fit(train,family,config,seed,PLAN); self.fit_calls+=1
        pt,pv=predict(net,prep,train),predict(net,prep,val)
        torch.save(net.state_dict(),path/'model.pt'); dump(path/'preprocessing.json',prep.stats)
        dump(path/'fit.json',dict(config=config,seed=seed,family=family,details=details,
             feature_names=rows[0]['feature_names'],cnn_channels=CHANNELS,
             train_dates=train['date'].tolist(),validation_dates=val['date'].tolist(),
             commit=self.prov['commit'],source_uncommitted=self.prov['scoped_dirty_or_untracked'],
             source_snapshot='source_snapshot',source_hashes=self.prov['source_hashes'],test_used=False))
        predictions(path/'daily_predictions.csv',{'train':train,'validation':val},{'train':pt,'validation':pv},seed)
        result=dict(seed=seed,config=config,artifact=str(path.relative_to(self.out)),
                    train_rmse=rmse(train['y_price'],pt),validation_rmse=rmse(val['y_price'],pv),
                    naive_train_rmse=rmse(train['y_price'],train['base']),naive_validation_rmse=rmse(val['y_price'],val['base']),
                    cv_rmse=float(np.mean([f['rmse'] for f in fold_scores])) if fold_scores else None,
                    cv_folds=[{k:v for k,v in f.items() if k!='details'} for f in fold_scores],
                    epochs=details['epochs'],parameters=details['parameters'],elapsed_seconds=time.monotonic()-start,
                    pred_train=pt,pred_validation=pv)
        dump(path/'scores.json',{k:v for k,v in result.items() if not k.startswith('pred_')})
        return result

    def add_trial(self,case,config,seed,result,phase='primary',alias=False):
        self.trials.append(dict(case_id=case['id'],protocol=case['protocol'],policy=case['policy'],interval=case['interval'],
             target=case['target'],family=case['family'],phase=phase,config_id=config['id'],seed=seed,
             train_days=case['train_days'],validation_days=case['validation_days'],
             train_rmse=result['train_rmse'],validation_rmse=result['validation_rmse'],
             naive_train_rmse=result['naive_train_rmse'],naive_validation_rmse=result['naive_validation_rmse'],
             cv_rmse=result['cv_rmse'],epochs=result['epochs'],parameters=result['parameters'],artifact=result['artifact'],
             reused_byte_identical_cohort=alias,commit=self.prov['commit'],source_uncommitted=self.prov['scoped_dirty_or_untracked']))

    def evaluate(self,case,rows,configurations,cv=True,phase='primary'):
        tr=pack([r for r in rows if r['split']=='train']); va=pack([r for r in rows if r['split']=='validation'])
        results=[]
        for config in configurations:
            seeds=[]
            for seed in PLAN['seeds']:
                path=self.out/'trials'/case['id']/config['id']/f'seed_{seed}'
                result=self.score_seed(tr,va,case['family'],config,seed,path,rows,cv)
                if result is None: break
                self.add_trial(case,config,seed,result,phase); seeds.append(result)
            if len(seeds)!=len(PLAN['seeds']):
                self.log('incomplete_config_budget_stop',case=case['id'],config=config['id']); continue
            mean_train=np.mean([r['pred_train'] for r in seeds],axis=0)
            mean_val=np.mean([r['pred_validation'] for r in seeds],axis=0)
            r=dict(config=config,seeds=seeds,ensemble_train_rmse=rmse(tr['y_price'],mean_train),
                   ensemble_validation_rmse=rmse(va['y_price'],mean_val),
                   seed_validation_rmse_mean=float(np.mean([r['validation_rmse'] for r in seeds])),
                   seed_validation_rmse_std=float(np.std([r['validation_rmse'] for r in seeds])),
                   cv_rmse=float(np.mean([r['cv_rmse'] for r in seeds])) if seeds[0]['cv_rmse'] is not None else None,
                   train_prediction=mean_train,validation_prediction=mean_val)
            results.append(r)
            self.log('configuration_completed',case=case['id'],config=config['id'],
                     validation_rmse=r['ensemble_validation_rmse'],naive_rmse=rmse(va['y_price'],va['base']),
                     cv_rmse=r['cv_rmse'],seed_std=r['seed_validation_rmse_std'])
        if not results: return None
        use_cv=results[0]['cv_rmse'] is not None
        chosen=min(results,key=lambda r:(r['cv_rmse'] if use_cv else r['ensemble_validation_rmse'],r['config']['width']))
        case.update(status='COMPLETE',selection_method='expanding_train_folds' if use_cv else 'exploratory_main_validation_small_data',
                    selected_config=chosen['config'],validation_rmse=chosen['ensemble_validation_rmse'],
                    train_rmse=chosen['ensemble_train_rmse'],seed_validation_std=chosen['seed_validation_rmse_std'],
                    seed_validation_scores=[r['validation_rmse'] for r in chosen['seeds']],
                    naive_validation_rmse=rmse(va['y_price'],va['base']),naive_train_rmse=rmse(tr['y_price'],tr['base']),
                    artifacts=[r['artifact'] for r in chosen['seeds']],all_config_count=len(results),
                    cv_selected_rmse=chosen['cv_rmse'])
        case['_chosen']=chosen; case['_rows']=rows
        directory=self.out/'cases'/case['id']; directory.mkdir(parents=True,exist_ok=False)
        dump(directory/'candidate.json',{k:v for k,v in case.items() if not k.startswith('_')})
        dump(directory/'dataset_metadata.json',[dict(date=r['date'],split=r['split'],**r['meta']) for r in rows])
        np.savez_compressed(directory/'development_dataset.npz',**pack(rows))
        predictions(directory/'ensemble_daily_predictions.csv',{'train':tr,'validation':va},
                    {'train':chosen['train_prediction'],'validation':chosen['validation_prediction']})
        return chosen

    def primary(self):
        for protocol,ivs in [('common_dates',['1m','5m']),('full_history_1m',['1m']),('full_history_5m',['5m'])]:
            for policy in PLAN['policies']:
                for target in PLAN['targets']:
                    for iv in ivs:
                        for family in PLAN['families']:
                            case=dict(id='__'.join([protocol,policy,target,iv,family]),protocol=protocol,policy=policy,
                                      target=target,interval=iv,family=family)
                            rows=self.builder.build(protocol,policy,iv,target)
                            nt=sum(r['split']=='train' for r in rows); nv=sum(r['split']=='validation' for r in rows)
                            case.update(train_days=nt,validation_days=nv)
                            if nt<PLAN['minimum_train_days'] or nv<PLAN['minimum_validation_days']:
                                case.update(status='SKIPPED',reason='insufficient_or_empty_train_validation_without_split_change')
                                self.cases.append(case); self.log('case_skipped',case=case['id'],train=nt,validation=nv); continue
                            key=signature(rows,family+'|'+target)
                            if key in self.cache:
                                old=self.cache[key]
                                for k,v in old.items():
                                    if k not in ['id','protocol','policy','target','interval','family']:
                                        case[k]=v
                                case['alias_of']=old['id']
                                for trial in list(self.trials):
                                    if trial['case_id']==old['id']:
                                        new=dict(trial,case_id=case['id'],protocol=protocol,policy=policy,
                                                 reused_byte_identical_cohort=True)
                                        self.trials.append(new)
                                self.cases.append(case); self.log('case_alias',case=case['id'],alias=old['id']); continue
                            choice=self.evaluate(case,rows,PLAN['configs'])
                            if choice is None: case.update(status='INCOMPLETE',reason='search_budget_exhausted')
                            else: self.cache[key]=case
                            self.cases.append(case)

    def baselines(self):
        scores=[]; daily=[]
        for protocol,ivs in [('common_dates',['1m','5m']),('full_history_1m',['1m']),('full_history_5m',['5m'])]:
            for policy in PLAN['policies']:
                for target in PLAN['targets']:
                    for iv in ivs:
                        rows=self.builder.build(protocol,policy,iv,target)
                        for part in ['train','validation']:
                            r=[x for x in rows if x['split']==part]
                            scores.append(dict(protocol=protocol,policy=policy,target=target,interval=iv,split=part,days=len(r),
                                naive_rmse=rmse([x['y_price'] for x in r],[x['base'] for x in r]) if r else '',
                                status='AVAILABLE' if r else 'NO_ELIGIBLE_DATES'))
                            for x in r:
                                daily.append(dict(protocol=protocol,policy=policy,target=target,interval=iv,split=part,date=x['date'],
                                                  target_price=x['y_price'],naive_price=x['base']))
        csvwrite(self.out/'naive_baseline_scores.csv',scores)
        csvwrite(self.out/'naive_daily_predictions.csv',daily)
        self.log('baselines_saved_before_first_fit',cohorts=len(scores))

    def stability(self,case):
        chosen=case['_chosen']; rows=[r for r in case['_rows'] if r['split']=='validation']
        y=np.array([r['y_price'] for r in rows]); base=np.array([r['base'] for r in rows]); pred=chosen['validation_prediction']
        n=len(rows); halves=[]
        for indices in np.array_split(np.arange(n),2):
            halves.append(dict(dates=[rows[i]['date'] for i in indices],days=len(indices),
                               model_rmse=rmse(y[indices],pred[indices]),naive_rmse=rmse(y[indices],base[indices])))
        seed_halves=[]
        for seed in chosen['seeds']:
            parts=[]
            for indices in np.array_split(np.arange(n),2):
                parts.append(dict(days=len(indices),model_rmse=rmse(y[indices],seed['pred_validation'][indices]),
                                  naive_rmse=rmse(y[indices],base[indices])))
            seed_halves.append(dict(seed=seed['seed'],halves=parts))
        passed=case['validation_rmse']<case['naive_validation_rmse'] and all(s<case['naive_validation_rmse'] for s in case['seed_validation_scores']) and all(h['days']>=2 and h['model_rmse']<h['naive_rmse'] for h in halves) and all(h['days']>=2 and h['model_rmse']<h['naive_rmse'] for seed in seed_halves for h in seed['halves'])
        return dict(conservative_promotion_gate=bool(passed),validation_halves=halves,
                    per_seed_validation_halves=seed_halves,
                    caution='Tiny chronological halves; heuristic only, not significance or reliable long-run stability')

    def augment_and_lock(self):
        groups={}
        for case in self.cases:
            if case['status']=='COMPLETE': groups.setdefault((case['protocol'],case['policy'],case['target']),[]).append(case)
        locks=[]; augmentations=[]
        for (protocol,policy,target),group in groups.items():
            primary=min(group,key=lambda c:(c['validation_rmse'],c['seed_validation_std'],c['id']))
            primary_stability=self.stability(primary); finalist=primary
            if protocol==PLAN['augmentation_protocol']:
                rows=self.builder.build(protocol,policy,primary['interval'],target,extra=True)
                assert [(r['date'],r['split']) for r in rows]==[(r['date'],r['split']) for r in primary['_rows']]
                for a,b in zip(rows,primary['_rows']):
                    assert a['base']==b['base'] and a['y_price']==b['y_price']
                augmented={k:v for k,v in primary.items() if not k.startswith('_') and k not in ['alias_of']}
                augmented['id']=primary['id']+'__other_frequency_features'
                augmented['augmentation']='observed_only_summaries_from_other_frequency_no_predictions'
                choice=self.evaluate(augmented,rows,[primary['selected_config']],cv=False,phase='supplementary')
                if choice:
                    augmentation=dict(primary=primary['id'],augmented=augmented['id'],same_dates_and_base_and_target=True,
                                      primary_validation_rmse=primary['validation_rmse'],augmented_validation_rmse=augmented['validation_rmse'],
                                      primary_seed_std=primary['seed_validation_std'],augmented_seed_std=augmented['seed_validation_std'])
                    if (augmented['validation_rmse'],augmented['seed_validation_std'])<(primary['validation_rmse'],primary['seed_validation_std']): finalist=augmented
                    augmentations.append(augmentation)
            else:
                augmentations.append(dict(primary=primary['id'],status='SKIPPED',reason='Predeclared supplementary budget limited to common_dates; no full-history cohort shrinkage'))
            evidence=self.stability(finalist)
            recommendation='NEURAL_EXPLORATORY_CANDIDATE' if evidence['conservative_promotion_gate'] else 'NAIVE'
            locks.append(dict(protocol=protocol,policy=policy,target_definition=target,
                 recommendation=recommendation,best_neural_diagnostic=finalist['id'],
                 primary_neural=primary['id'],family=finalist['family'],interval=finalist['interval'],
                 supplemental_features=finalist.get('augmentation','none'),configuration=finalist['selected_config'],
                 train_days=finalist['train_days'],validation_days=finalist['validation_days'],
                 validation_rmse=finalist['validation_rmse'],naive_validation_rmse=finalist['naive_validation_rmse'],
                 per_seed_validation_rmse=finalist['seed_validation_scores'],seed_std=finalist['seed_validation_std'],
                 seed_aggregation=PLAN['seed_aggregation'],seeds=PLAN['seeds'],model_artifacts=finalist['artifacts'],
                 preprocessing_artifacts=[a+'/preprocessing.json' for a in finalist['artifacts']],
                 evidence=evidence,checkpoint_commit=self.prov['commit'],source_uncommitted=self.prov['scoped_dirty_or_untracked'],
                 train_validation_refit_performed=False,test_evaluated=False,
                 target_verified_official=False,target_definition_chosen_by_score=False,
                 model_artifacts_ready_for_later_test=True,final_test_ready_technically=False,final_test_runner_implemented=False,
                 final_test_limitations=['User must authorize final test separately',
                    'Afternoon definitions remain separate; confirm interpretation before final evaluation',
                    'Timestamp/arrival/calendar and official-close claims remain unverified',
                    'Few validation days cannot establish reliability; strict common afternoon skipped']))
        dump(self.out/'locked_candidates.json',locks)
        dump(self.out/'supplementary_comparisons.json',augmentations)
        return locks

    def finish(self,locks):
        csvwrite(self.out/'all_trials.csv',self.trials)
        public=[{k:v for k,v in c.items() if not k.startswith('_')} for c in self.cases]
        dump(self.out/'all_cases.json',public)
        dump(self.out/'builder_access.json',self.builder.access_log)
        summary=dict(actual_seed_trials=self.actual_trials,model_fit_calls=self.fit_calls,recorded_trial_rows_including_aliases=len(self.trials),
                     elapsed_seconds=time.monotonic()-self.started,budget_exhausted=self.budget_exhausted,
                     cases_completed=sum(c['status']=='COMPLETE' for c in self.cases),cases_skipped=sum(c['status']=='SKIPPED' for c in self.cases),
                     test_opened=False,test_evaluated=False,train_validation_refit=False,
                     locked_tracks=len(locks),commit=self.prov['commit'],source_uncommitted=self.prov['scoped_dirty_or_untracked'])
        dump(self.out/'run_summary.json',summary)
        lines=['# KBANK development search — no test access','',
               f"Checkpoint {self.prov['commit']}; source uncommitted={self.prov['scoped_dirty_or_untracked']}. Source snapshot archived.",
               '', '| Protocol | Policy | Target | Recommendation | Best neural | Interval | Val RMSE | Naive | Seed std | Train/Val |',
               '|---|---|---|---|---|---|---:|---:|---:|---|']
        for r in locks:
            lines.append(f"| {r['protocol']} | {r['policy']} | {r['target_definition']} | {r['recommendation']} | {r['family']} | {r['interval']} | {r['validation_rmse']:.4f} | {r['naive_validation_rmse']:.4f} | {r['seed_std']:.4f} | {r['train_days']}/{r['validation_days']} |")
        lines+=['','Policies/target meanings/protocols are separate tracks; do not rank across their different date cohorts.',
                'Strict common afternoon has no validation and is skipped. Full-history 1m aliases byte-identical common 1m cases.',
                'NEURAL_EXPLORATORY_CANDIDATE is a conservative validation heuristic, not a claim of statistical significance.',
                'Saved model scores belong to train-only fits; no train+validation refit or test evaluation occurred.',
                'Target afternoon continuous and feed-day-end remain distinct proxies; no official closing-price claim.',
                '',json.dumps(summary,indent=2)]
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        self.log('search_finished',**summary); self.progress.close()

def main():
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--run-id',required=True); args=p.parse_args()
    out=ROOT/'kbank/task1_session/runs'/args.run_id; out.mkdir(parents=True,exist_ok=False)
    check=json.loads((ROOT/'kbank/task1_session/runs/builder_verification_v2/builder_checks.json').read_text())
    assert check['passed']
    assert check['source_sha256']==hashlib.sha256((Path(__file__).parent/'dataset.py').read_bytes()).hexdigest()
    assert (ROOT/'kbank/task1_session/runs/builder_verification_v2/runtime_checks.json').exists()
    search=Search(out)
    try:
        search.baselines(); search.primary(); locks=search.augment_and_lock(); search.finish(locks)
    except Exception as exc:
        csvwrite(out/'partial_trials.csv',search.trials)
        dump(out/'failure.json',dict(error=repr(exc),test_opened=False))
        raise

if __name__=='__main__': main()
