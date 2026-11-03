"""Reload development artifacts without training or test access; retain failure audit."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
import torch
from dataset import ROOT, STOP
from models import Network, Preprocessor, predict, rmse

def read_json(path): return json.loads(path.read_text(encoding='utf-8'))
def read_csv(path):
    with path.open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-id',required=True); args=p.parse_args()
    run=ROOT/'kbank/task1_session/runs'/args.run_id
    torch.set_num_threads(1)
    provenance=read_json(run/'provenance.json')
    original_source_matches=all(hashlib.sha256((run/'source_snapshot'/name).read_bytes()).hexdigest()==h
                                for name,h in provenance['source_hashes'].items())
    assert original_source_matches
    trials=read_csv(run/'all_trials.csv'); summary=read_json(run/'run_summary.json')
    unique={r['artifact']:r for r in trials}
    assert len(unique)==summary['actual_seed_trials']
    results=[]; cv_reloads=0
    for relative,trial in unique.items():
        path=run/relative; info=read_json(path/'fit.json'); stats=read_json(path/'preprocessing.json')
        caseid=Path(relative).parts[1]
        with np.load(run/'cases'/caseid/'development_dataset.npz',allow_pickle=False) as packed:
            data={k:packed[k] for k in packed.files}
        assert all(d<STOP for d in data['date'])
        train_dates={str(d) for d,s in zip(data['date'],data['split']) if s=='train'}
        val_dates={str(d) for d,s in zip(data['date'],data['split']) if s=='validation'}
        assert train_dates.isdisjoint(val_dates) and set(stats['fit_dates'])==train_dates
        model=Network(info['family'],info['config']['width'],2*len(stats['dense']['mean']),data['seq'].shape[1:],2*len(stats['extra']['mean']))
        model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
        prep=Preprocessor(); prep.stats=stats
        # Replay the original train and validation batch sizes separately. CPU float32
        # GEMM may round differently if replayed as one larger combined batch.
        actual=np.empty(len(data['date']),dtype=float)
        for part in ['train','validation']:
            indices=data['split']==part
            actual[indices]=predict(model,prep,{k:v[indices] for k,v in data.items()})
        saved=read_csv(path/'daily_predictions.csv')
        saved_map={r['date']:float(r['predicted_price']) for r in saved}
        expected=np.array([saved_map[str(d)] for d in data['date']])
        difference=float(np.max(np.abs(actual-expected)))
        assert difference<1e-5,(relative,difference)
        vi=data['split']=='validation'
        score=rmse(data['y_price'][vi],actual[vi]); naive=rmse(data['y_price'][vi],data['base'][vi])
        assert np.isclose(score,float(trial['validation_rmse']),rtol=0,atol=1e-5)
        assert np.isclose(naive,float(trial['naive_validation_rmse']),rtol=0,atol=1e-10)
        for fold in sorted(path.glob('fold_*')):
            fi=read_json(fold/'fit.json'); fs=read_json(fold/'preprocessing.json')
            assert set(fs['fit_dates'])==set(fi['fit_dates'])
            assert max(fs['fit_dates'])<min(fi['validation_dates'])
            indices=np.array([str(d) in set(fi['validation_dates']) for d in data['date']])
            fd={k:v[indices] for k,v in data.items()}
            fm=Network(info['family'],info['config']['width'],2*len(fs['dense']['mean']),fd['seq'].shape[1:],2*len(fs['extra']['mean']))
            fm.load_state_dict(torch.load(fold/'model.pt',map_location='cpu',weights_only=True))
            fp=Preprocessor(); fp.stats=fs
            assert np.isclose(rmse(fd['y_price'],predict(fm,fp,fd)),fi['rmse'],rtol=0,atol=1e-5)
            cv_reloads+=1
        results.append(dict(artifact=relative,max_prediction_difference=difference,validation_rmse=score,
                            naive_rmse=naive,train_days=len(train_dates),validation_days=len(val_dates)))
    for c in read_json(run/'all_cases.json'):
        if c['status']!='COMPLETE': continue
        rows=[r for r in trials if r['case_id']==c['id'] and r['phase']=='primary']
        assert len(rows)==6
        selection=[]
        for config in ['small4','small8']:
            rr=[r for r in rows if r['config_id']==config]
            assert sorted(int(r['seed']) for r in rr)==[0,1,2]
            if c['selection_method']=='expanding_train_folds':
                selection.append((np.mean([float(r['cv_rmse']) for r in rr]),config))
        if selection: assert min(selection)[1]==c['selected_config']['id']
    locks=read_json(run/'locked_candidates.json')
    for lock in locks:
        assert lock['seeds']==[0,1,2] and len(lock['model_artifacts'])==3
        assert not lock['test_evaluated'] and not lock['train_validation_refit_performed']
        assert not lock['target_definition_chosen_by_score']
        if lock['recommendation']!='NAIVE': assert lock['evidence']['conservative_promotion_gate']
    report=dict(passed=True,models_reloaded=len(results),cv_models_reloaded=cv_reloads,
         maximum_prediction_difference=max(r['max_prediction_difference'] for r in results),
         original_source_snapshot_hashes_match=True,all_seeds_present=True,cv_config_selection_rechecked=True,
         naive_and_model_validation_scores_recomputed=True,train_preprocessing_scope_rechecked=True,
         sealed_test_opened=False,test_evaluated=False,retraining_performed=False,
         checkpoint_commit=provenance['commit'],training_source_uncommitted=provenance['scoped_dirty_or_untracked'],
         original_process_status='failed_after_all_artifacts_saved_in_final_log_only' if (run/'failure.json').exists() else 'completed',
         postprocessing_source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    output=run/'artifact_verification.json'
    assert not output.exists(), 'Do not overwrite verification evidence'
    output.write_text(json.dumps(report,indent=2)+'\n')
    (run/'artifact_verification_details.json').write_text(json.dumps(results,indent=2)+'\n')
    verified_locks=[dict(lock,model_artifacts_verified=True,final_test_ready_technically=False,
                        final_test_runner_implemented=False,readiness_note='Saved models verified; a separately authorized test runner and target interpretation review are still required') for lock in locks]
    (run/'locked_candidates_verified.json').write_text(json.dumps(verified_locks,indent=2)+'\n')
    notes=dict(training_repeated=False,numerical_models_or_configs_changed=False,
               original_training_exit='Final logger duplicate elapsed_seconds key after saving all artifacts; failure.json retained',
               postprocessing_fix='Logger key handling fixed for future runs; verification replays original separate train/val batch sizes',
               first_verification_attempt='Combined-batch replay differed by 0.00001371 baht in CPU float32; corrected replay rather than relaxing tolerance',
               original_lock_preserved=True,verified_lock_readiness_only_corrected=True)
    (run/'postprocessing_notes.json').write_text(json.dumps(notes,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
