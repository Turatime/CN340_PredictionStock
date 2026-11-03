"""Freeze verified development candidates and readiness metadata; no fitting/test."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import csv
import numpy as np
from dataset import ROOT, COMMON, CHANNELS

def load(p): return json.loads(p.read_text(encoding='utf-8'))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-id',required=True); p.add_argument('--lock-version',type=int,default=2); args=p.parse_args()
    run=ROOT/'kbank/task1_session/runs'/args.run_id
    audit=load(run/'artifact_verification.json'); assert audit['passed']
    original=load(run/'provenance.json'); policy=load(COMMON/'gap_policy_review/policy_proposal.json')
    candidates=load(run/'locked_candidates_verified.json')
    for lock in candidates:
        seed_halves=[]
        for seed,relative in zip(lock['seeds'],lock['model_artifacts']):
            with (run/relative/'daily_predictions.csv').open(newline='',encoding='utf-8') as f:
                rows=[r for r in csv.DictReader(f) if r['split']=='validation']
            parts=[]
            for indices in np.array_split(np.arange(len(rows)),2):
                model=float(np.sqrt(np.mean([(float(rows[i]['target_price'])-float(rows[i]['predicted_price']))**2 for i in indices])))
                naive=float(np.sqrt(np.mean([(float(rows[i]['target_price'])-float(rows[i]['naive_price']))**2 for i in indices])))
                parts.append(dict(days=len(indices),dates=[rows[i]['date'] for i in indices],model_rmse=model,naive_rmse=naive))
            seed_halves.append(dict(seed=seed,halves=parts))
        stricter=lock['evidence']['conservative_promotion_gate'] and all(h['days']>=2 and h['model_rmse']<h['naive_rmse'] for seed in seed_halves for h in seed['halves'])
        lock['earlier_recommendation_preserved_for_audit']=lock['recommendation']
        lock['recommendation']='NEURAL_EXPLORATORY_CANDIDATE' if stricter else 'NAIVE'
        lock['evidence']['per_seed_validation_halves']=seed_halves
        lock['evidence']['conservative_promotion_gate']=bool(stricter)
        lock['evidence']['audit_correction']='Enforce predeclared training_plan.json: every seed must beat naive in both chronological halves, not only overall plus ensemble halves'
        artifacts=[]
        for relative in lock['model_artifacts']:
            path=run/relative; fit=load(path/'fit.json'); prep=load(path/'preprocessing.json')
            assert all(d<'2026-10-12' for d in prep['fit_dates'])
            artifacts.append(dict(seed=fit['seed'],epochs=fit['details']['epochs'],parameter_count=fit['details']['parameters'],
                 model=(Path(relative)/'model.pt').as_posix(),preprocessing=(Path(relative)/'preprocessing.json').as_posix(),
                 model_sha256=hashlib.sha256((path/'model.pt').read_bytes()).hexdigest(),
                 preprocessing_sha256=hashlib.sha256((path/'preprocessing.json').read_bytes()).hexdigest()))
        first=load(run/lock['model_artifacts'][0]/'fit.json')
        lock['neural_artifacts_locked']=artifacts
        lock['input_contract']=dict(timezone='Asia/Bangkok',timestamp_semantics='bar_start_assumed_pending_provider_confirmation',
              P='previous observed trading day [15:30,16:30)',M='target day [11:30,12:30)',
              blocks=['P'] if lock['target_definition']=='morning' else ['P','M'],
              prediction_deadline_exclusive='09:30' if lock['target_definition']=='morning' else '13:00',
              base_definition='previous feed day-end close' if lock['target_definition']=='morning' else 'current morning feed close',
              bar_rule='bar_start >= window_start and bar_start + interval <= window_end')
        lock['policy_definition']=policy[lock['policy']]
        lock['policy_authorization']='User explicitly authorized strict and masked for experiments; common proposal audit remains unchanged'
        lock['feature_configuration']=dict(family=lock['family'],ann_observed_summary_features=first['feature_names'],
              cnn_sequence_channels=CHANNELS,cnn_calendar=['dow_sin','dow_cos'],missing_feature_valid_mask=True,
              transform='saved train-only preprocessing JSON',supplementary=lock['supplemental_features'])
        lock['recommended_forecaster']=dict(kind='naive' if lock['recommendation']=='NAIVE' else lock['family'],
              baseline_rule=lock['input_contract']['base_definition'],neural_artifacts_used=lock['recommendation']!='NAIVE')
        lock['feature_search']='Fixed predeclared features; no adaptive feature selection'
    destination=run/f'configuration_lock_v{args.lock_version}.json'; assert not destination.exists()
    frozen=dict(version=args.lock_version,run_id=args.run_id,checkpoint_commit=original['commit'],training_source_uncommitted=True,
         original_training_source_hashes=original['source_hashes'],source_snapshot='source_snapshot',
         scores_belong_to_saved_train_only_models=True,no_train_validation_refit=True,test_opened=False,test_evaluated=False,
         previous_lock_preserved='configuration_lock_v1.json',
         correction='Metadata/selection-gate audit only; no new training, tuning, features, weights or score changes',candidates=candidates)
    destination.write_text(json.dumps(frozen,indent=2)+'\n')
    readiness=dict(model_artifacts_verified=True,configuration_locked=True,naive_baselines_saved=True,
         final_test_runner_implemented=False,test_access_authorized=False,test_opened=False,
         before_final_test=['Explicitly authorize a one-time test evaluation with these locks',
            'Confirm whether to evaluate both afternoon proxy definitions separately or select meaning by task specification, never scores',
            'Acknowledge tiny common-date validation cohorts and skipped strict-afternoon tracks',
            'Resolve provider timestamp/arrival/calendar/adjusted-price and official-close requirements if those claims are required'],
         prohibited=['No further validation-driven tuning after unlocking test','No test-driven policy/target/feature selection',
                     'Do not attach old validation scores to a train+validation refit'],
         finalizer_source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         scoped_git_status=subprocess.check_output(['git','status','--porcelain=v1','--','kbank/task1_session'],cwd=ROOT,text=True))
    ready_path=run/f'final_test_readiness_v{args.lock_version}.json'; assert not ready_path.exists()
    ready_path.write_text(json.dumps(readiness,indent=2)+'\n')
    print(json.dumps(dict(locked_tracks=len(candidates),lock_file=str(destination),test_opened=False,final_test_runner_implemented=False),indent=2))

if __name__=='__main__': main()
