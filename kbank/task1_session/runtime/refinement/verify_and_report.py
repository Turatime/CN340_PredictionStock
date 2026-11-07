"""Verify paired v2 saved fits, gate and preserved baseline; write full comparison."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import csv
import hashlib
import json
import numpy as np
import torch
from dataset import ROOT,STOP
from models import Network,Preprocessor,predict,rmse

RUN=ROOT/'kbank/task1_session/runs/dev_20261029_v2'
OLD=ROOT/'kbank/task1_session/runs/dev_20261029_v1'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def read(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def reconcile_candidate_pool():
    # A global budget may stop a new family before fitting. Its valid v1 baseline
    # must still remain in the track's comparison pool, including full-history tracks.
    groups={}
    for source,root in [('dev_20261029_v1',OLD),('dev_20261029_v2',RUN)]:
        for case in load(root/'all_cases.json'):
            if case['status']=='COMPLETE':
                key=tuple(case[k] for k in ['protocol','policy','target'])
                groups.setdefault(key,[]).append((source,root,case))
    locks=[]
    for (protocol,policy,target),candidates in groups.items():
        source,root,case=min(candidates,key=lambda x:(x[2]['validation_rmse'],x[2]['seed_validation_std'],x[0],x[2]['id']))
        predictions=[];details=[]
        for seed,artifact in zip([0,1,2],case['artifacts']):
            rows=[r for r in read(root/artifact/'daily_predictions.csv') if r['split']=='validation']
            assert all(r['date']<STOP for r in rows)
            predictions.append(np.array([float(r['predicted_price']) for r in rows]))
            fit=load(root/artifact/'fit.json')
            details.append(dict(seed=seed,epochs=fit['details']['epochs'],model=(Path(artifact)/'model.pt').as_posix(),
                preprocessing=(Path(artifact)/'preprocessing.json').as_posix(),
                model_sha256=hashlib.sha256((root/artifact/'model.pt').read_bytes()).hexdigest()))
        y=np.array([float(r['target_price']) for r in rows]);base=np.array([float(r['base_price']) for r in rows])
        ensemble=np.mean(predictions,axis=0);naive=rmse(y,base);overall=rmse(y,ensemble)
        halves=[];seed_halves=[]
        for ix in np.array_split(np.arange(len(y)),2):
            halves.append(dict(days=len(ix),dates=[rows[i]['date'] for i in ix],model_rmse=rmse(y[ix],ensemble[ix]),naive_rmse=rmse(y[ix],base[ix])))
        for seed,pred in enumerate(predictions):
            seed_halves.append(dict(seed=seed,halves=[dict(days=len(ix),model_rmse=rmse(y[ix],pred[ix]),naive_rmse=rmse(y[ix],base[ix])) for ix in np.array_split(np.arange(len(y)),2)]))
        scores=[rmse(y,p) for p in predictions]
        passed=overall<naive and all(s<naive for s in scores) and all(h['days']>=2 and h['model_rmse']<h['naive_rmse'] for h in halves) and all(h['days']>=2 and h['model_rmse']<h['naive_rmse'] for s in seed_halves for h in s['halves'])
        oldbest=min((c for s,r,c in candidates if s=='dev_20261029_v1'),key=lambda c:c['validation_rmse'])
        lock=dict(protocol=protocol,policy=policy,target_definition=target,recommendation='NEURAL_EXPLORATORY_CANDIDATE' if passed else 'NAIVE',
            family=case['family'],interval=case['interval'],diagnostic_source_run=source,best_neural_diagnostic=case['id'],
            configuration=case['selected_config'],train_days=case['train_days'],validation_days=case['validation_days'],
            train_rmse=case['train_rmse'],validation_rmse=overall,naive_validation_rmse=naive,
            old_track_best_validation_rmse=oldbest['validation_rmse'],per_seed_validation_rmse=scores,seed_std=float(np.std(scores)),
            seeds=[0,1,2],seed_aggregation='arithmetic mean of price predictions',model_artifact_root=str(root.relative_to(ROOT)),
            model_artifacts=case['artifacts'],neural_artifacts_locked=details,features_unchanged=True,
            validation_reused_not_independent_evidence=True,train_validation_refit_performed=False,test_evaluated=False,
            evidence=dict(conservative_promotion_gate=bool(passed),validation_halves=halves,per_seed_validation_halves=seed_halves,
                          caution='Unchanged v1 gate, adaptive reused validation; no independent evidence'),
            model_pool_includes_all_original_completed_cases=True,gate_unchanged=True)
        locks.append(lock)
    result=dict(run_id='dev_20261029_v2',candidates=locks,test_opened=False,
        previous_lock_preserved='configuration_lock_refinement_v1.json',
        selection_pool_note='Retain every valid v1 baseline even if a new counterpart was not fitted due to budget; no model scores or training changed')
    target=RUN/'configuration_lock_refinement_v2.json';assert not target.exists()
    target.write_text(json.dumps(result,indent=2)+'\n')
    return locks

def main():
    assert not (RUN/'verification.json').exists()
    torch.set_num_threads(1)
    trials=read(RUN/'all_trials.csv');unique={r['artifact']:r for r in trials}
    summary=load(RUN/'run_summary.json');assert len(unique)==summary['actual_seed_trials']
    differences=[];folds=0
    old_cases={c['id']:c for c in load(OLD/'all_cases.json')}
    for relative,trial in unique.items():
        d=RUN/relative;info=load(d/'fit.json');prep=Preprocessor();prep.stats=load(d/'preprocessing.json')
        caseid=Path(relative).parts[1]
        data_path=RUN/'cases'/caseid/'development_dataset.npz'
        if not data_path.exists():
            # A budget stop can leave completed individual seeds without a complete config.
            # Runner already asserted byte-equivalent paired arrays before those fits.
            old=old_cases[caseid]
            data_path=OLD/'cases'/old.get('alias_of',caseid)/'development_dataset.npz'
        with np.load(data_path,allow_pickle=False) as f:data={k:f[k] for k in f.files}
        assert all(date<STOP for date in data['date'])
        train={str(date) for date,part in zip(data['date'],data['split']) if part=='train'}
        validation={str(date) for date,part in zip(data['date'],data['split']) if part=='validation'}
        assert set(prep.stats['fit_dates'])==train and not train&validation
        assert prep.stats['target']['mean']==0.
        model=Network(info['family'],info['config']['width'],2*len(prep.stats['dense']['mean']),data['seq'].shape[1:],2*len(prep.stats['extra']['mean']))
        model.load_state_dict(torch.load(d/'model.pt',map_location='cpu',weights_only=True))
        saved={r['date']:r for r in read(d/'daily_predictions.csv')}
        for part in ['train','validation']:
            ix=data['split']==part;block={k:v[ix] for k,v in data.items()}
            predicted=predict(model,prep,block)
            expected=np.array([float(saved[str(date)]['predicted_price']) for date in block['date']])
            diff=float(np.max(np.abs(predicted-expected)));differences.append(diff);assert diff<1e-5
            assert np.isclose(rmse(block['y_price'],predicted),float(trial[part+'_rmse']),rtol=0,atol=1e-5)
        for fold in d.glob('fold_*'):
            fi=load(fold/'fit.json');pp=Preprocessor();pp.stats=load(fold/'preprocessing.json')
            assert set(pp.stats['fit_dates'])==set(fi['fit_dates']) and max(fi['fit_dates'])<min(fi['validation_dates'])
            indices=np.array([str(date) in set(fi['validation_dates']) for date in data['date']]);block={k:v[indices] for k,v in data.items()}
            fm=Network(info['family'],info['config']['width'],2*len(pp.stats['dense']['mean']),block['seq'].shape[1:],2*len(pp.stats['extra']['mean']))
            fm.load_state_dict(torch.load(fold/'model.pt',map_location='cpu',weights_only=True))
            assert np.isclose(rmse(block['y_price'],predict(fm,pp,block)),fi['rmse'],rtol=0,atol=1e-5);folds+=1
    # Recheck selection by all seeds, using train CV where eligible, otherwise main val.
    for case in load(RUN/'all_cases.json'):
        if case['status']!='COMPLETE':continue
        group=[r for r in trials if r['case_id']==case['id']]
        ranks=[]
        for config in ['anchored','compact_shrink']:
            rr=[r for r in group if r['config_id']==config]
            if len(rr)!=3:
                assert config!=case['selected_config']['id']
                continue
            assert sorted(int(r['seed']) for r in rr)==[0,1,2]
            if case['selection_method']=='expanding_train_folds':
                ranks.append((np.mean([float(r['cv_rmse']) for r in rr]),2 if config=='compact_shrink' else 4,config))
        if ranks:assert min(ranks)[2]==case['selected_config']['id']
    locks=reconcile_candidate_pool()
    for lock in locks:
        e=lock['evidence']
        expected=lock['validation_rmse']<lock['naive_validation_rmse'] and all(x<lock['naive_validation_rmse'] for x in lock['per_seed_validation_rmse']) and all(h['days']>=2 and h['model_rmse']<h['naive_rmse'] for h in e['validation_halves']) and all(h['days']>=2 and h['model_rmse']<h['naive_rmse'] for s in e['per_seed_validation_halves'] for h in s['halves'])
        assert bool(expected)==e['conservative_promotion_gate']
        assert (lock['recommendation']=='NAIVE')== (not expected)
    audit=load(RUN/'old_audit.json')
    assert all(hashlib.sha256((OLD/p).read_bytes()).hexdigest()==h for p,h in audit['old_artifact_hashes'].items())
    verification=dict(passed=True,models_reloaded=len(unique),cv_models_reloaded=folds,
        maximum_prediction_difference=max(differences),old_artifacts_unchanged=True,gate_unchanged_and_recomputed=True,
        train_only_scalers_rechecked=True,paired_cohorts_checked_by_runner=True,test_opened=False,validation_reused=True,
        postprocessor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (RUN/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    comparisons=read(RUN/'before_after_all_variants.csv')
    coverage=[]
    new_by_id={c['id']:c for c in load(RUN/'all_cases.json')}
    for case_id,old in old_cases.items():
        for config in ['anchored','compact_shrink']:
            rr=[r for r in trials if r['case_id']==case_id and r['config_id']==config]
            coverage.append(dict(case_id=case_id,config=config,completed_seeds=','.join(r['seed'] for r in rr),
                status='COMPLETE' if len(rr)==3 else 'SKIPPED_NO_VALIDATION' if old['status']!='COMPLETE' else 'INCOMPLETE_OR_NOT_STARTED_BUDGET',
                eligible_for_selection=len(rr)==3,new_case_status=new_by_id[case_id]['status']))
    with (RUN/'trial_coverage.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(coverage[0]));w.writeheader();w.writerows(coverage)
    lines=['# วิเคราะห์และปรับปรุง KBANK Task 1 รุ่น v2','',
        'ดู OLD_RESULTS_AUDIT.md สำหรับผลเดิมครบทุก protocol/policy/family/interval และ old_audit.json สำหรับ seed/ช่วงเวลา',
        'โค้ด/แผนรันใหม่อยู่ runtime/refinement และ source_snapshot/refinement; ไม่แก้ builder หรือโมเดลรุ่นเดิม',
        'validation เดิมถูกใช้ซ้ำและใช้สร้างสมมติฐานแล้ว ผลนี้ไม่ใช่หลักฐานอิสระหรือ final test',
        '', '## จำนวนวันไม่เปลี่ยน',
        '| Protocol/policy | เช้า Train/Val | บ่ายแต่ละนิยาม Train/Val |',
        '|---|---:|---:|','| common และ full_history_1m strict | 5/2 | 3/0 (ข้าม) |',
        '| common และ full_history_1m masked | 8/5 | 4/3 |',
        '| full_history_5m ทั้งสอง policy | 71/5 | 70/5 |',
        '', '## ตรวจความถูกต้องและสมมติฐาน',
        'ไม่พบ bug ของ window/cutoff/target scaling/price inverse/train-only preprocessing หรือ corrected gate v2 ที่ทำให้คะแนนเดิมผิด',
        'Loss เดิมเป็น scaled-return MSE ไม่ใช่ price-weighted MSE แต่เป็น objective ที่ใช้ได้ และวัด model selection ด้วย price RMSE จริง',
        'ไม่ผ่อน gate: ทุก seed ต้องชนะ naive ทั้งสองช่วง ช่วงละ >=2 วัน และ ensemble/ทุก seed ต้องชนะโดยรวม',
        'anchor เปลี่ยน inductive bias ให้เริ่มจาก naive (zero-centered return + zero head) ลด prior จาก mean-return ของชุดเล็ก',
        'compact_shrink ลด width เหลือ 2 และเพิ่ม penalty predicted normalized return squared lambda=1 เป็น bundle จึงแยกผล capacity/penalty ไม่ได้',
        'เพิ่ม epoch 0 เป็นตัวเลือกเฉพาะ inner-train tail; ไม่ใช้ main validation เลือก epochs ไม่มี label imputation',
        '', '## ก่อน–หลังทุก variant',
        'แต่ละแถวใช้วัน/base/target/features/split และ mean-price ensemble seeds 0/1/2 ตรงรุ่นเดิม',
        'ΔVal = ใหม่ − เดิม; ค่าลบคือดีขึ้น ทั้ง train และ validation RMSE เป็นบาท',
        '| Protocol | Policy | Target | Model | Variant | Train/Val | Train เดิม→ใหม่ | Val เดิม→ใหม่ | Naive Val | ΔVal | Seed std เดิม→ใหม่ |',
        '|---|---|---|---|---|---|---|---|---:|---:|---|']
    for r in comparisons:
        lines.append(f"| {r['protocol']} | {r['policy']} | {r['target']} | {r['family']}-{r['interval']} | {r['variant']} | {r['train_days']}/{r['validation_days']} | {float(r['old_train_rmse']):.4f}→{float(r['new_train_rmse']):.4f} | {float(r['old_validation_rmse']):.4f}→{float(r['new_validation_rmse']):.4f} | {float(r['naive_validation_rmse']):.4f} | {float(r['change_rmse']):+.4f} | {float(r['old_seed_std']):.4f}→{float(r['seed_std']):.4f} |")
    lines+=['','คะแนนราย seed, % ดีขึ้น/แย่ลง และ CV-selection flags อยู่ before_after_all_variants.csv / all_trials.csv',
        'เก็บทุก variant รวมที่แย่ลง และ aliases ไม่ใช่ข้อมูลหรือการทดลองอิสระเพิ่ม',
        '', '## ผู้สมัครหลังเทียบรุ่นเดิมกับรุ่นใหม่',
        '| Protocol | Policy | Target | คำแนะนำ | Diagnostic รุ่น/โมเดล | Val | Naive | Seed std |',
        '|---|---|---|---|---|---:|---:|---:|']
    for c in locks:
        lines.append(f"| {c['protocol']} | {c['policy']} | {c['target_definition']} | {c['recommendation']} | {c['diagnostic_source_run']}/{c['family']}-{c['interval']}/{c['configuration']['id']} | {c['validation_rmse']:.4f} | {c['naive_validation_rmse']:.4f} | {c['seed_std']:.4f} |")
    lines+=['','ใช้ configuration_lock_refinement_v2.json; artifact_root ระบุว่าต้องโหลดโมเดลจาก v1 หรือ v2 อย่างชัดเจน',
        'selection pool รวมผู้สมัคร v1 ที่ครบทุกกรณี แม้รุ่นใหม่บางกรณีหยุดเพราะงบ; ไม่ตัด baseline เดิมออกเพราะไม่มี counterpart ใหม่',
        'ไม่เลือกนิยาม target จากคะแนน และไม่เปรียบเทียบความถี่ด้วยคนละช่วงประวัติ',
        'ไม่อ้าง underfit จากคะแนนไม่ดีเพียงอย่างเดียว; การลด train fit/variance หลัง regularization เป็นหลักฐานประกอบ แต่ไม่พิสูจน์ generalization',
        'ฟีเจอร์เสริมเดิมเพิ่ม parameters และลด train error แต่เพิ่ม validation error สอดคล้อง overfit อย่างไรก็ตามไม่มี ablation แยกมิติ/initialization จึงยังอธิบายเหตุแน่ชัดไม่ได้; รอบนี้ไม่ทดลองซ้ำ',
        '', '## ขอบเขตผลและสเตปถัดไป',
        'ยังไม่เปิด sealed_test ไม่เปลี่ยน split/quality/target ไม่ commit/push และไม่ทำระบบส่งคำทำนาย',
        'บ่ายยังเป็นสอง proxy แยกกัน ไม่อ้าง official closing auction; เรื่อง provider timestamp/arrival/calendar ยังเป็นข้อจำกัดเดิม',
        'สเตปถัดไปหนึ่งสเตป: เพิ่มประวัติข้อมูลระดับนาที/ข้อมูล development ในอนาคตที่ยังไม่ถูกใช้จูน แล้วตรึงวิธีเปรียบเทียบก่อนดู labels ใหม่ โดยไม่ย้ายวัน test ปัจจุบันมาพัฒนา',
        'trial_coverage.csv แสดง configs ที่ครบสาม seeds / ข้ามเพราะไม่มี validation / ไม่ครบหรือยังไม่เริ่มเพราะงบหมด; ไม่เลือกจาก seeds ที่ยังไม่ครบ',
        '', '## Verification / budget', '```json',json.dumps(summary,indent=2),'```','```json',json.dumps(verification,indent=2),'```']
    (RUN/'REFINEMENT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(verification,indent=2));print(json.dumps(locks,indent=2))

if __name__=='__main__':main()
