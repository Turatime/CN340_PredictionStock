"""Read-only v1 audit and pre-training checks; never accesses test."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import csv
import hashlib
import json
import numpy as np
from dataset import ROOT, Builder, pack
from models import Preprocessor, rmse

OLD=ROOT/'kbank/task1_session/runs/dev_20261029_v1'
OUT=ROOT/'kbank/task1_session/runs/dev_20261029_v2'

def load(p): return json.loads(p.read_text(encoding='utf-8'))
def read(p):
    with p.open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))
def write(p,rows):
    if not rows:return
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    cases=load(OLD/'all_cases.json'); trials=read(OLD/'all_trials.csv')
    locks=load(OLD/'configuration_lock_v2.json')['candidates']
    summaries=[]; daily=[]; traces=[]; datasets={}
    for c in cases:
        if c['status']!='COMPLETE':continue
        d=dict(protocol=c['protocol'],policy=c['policy'],target=c['target'],interval=c['interval'],family=c['family'],
               case_id=c['id'],train_days=c['train_days'],validation_days=c['validation_days'],
               train_rmse=c['train_rmse'],validation_rmse=c['validation_rmse'],
               naive_train_rmse=c['naive_train_rmse'],naive_validation_rmse=c['naive_validation_rmse'],
               train_skill_pct=100*(1-c['train_rmse']/c['naive_train_rmse']),
               validation_skill_pct=100*(1-c['validation_rmse']/c['naive_validation_rmse']),
               seed_validation_rmse=json.dumps(c['seed_validation_scores']),seed_std=c['seed_validation_std'],
               config=json.dumps(c['selected_config']),selection_method=c['selection_method'])
        summaries.append(d)
        for seed,artifact in enumerate(c['artifacts']):
            for r in read(OLD/artifact/'daily_predictions.csv'):
                assert r['date']<'2026-10-21'
                daily.append(dict(case_id=c['id'],seed=seed,date=r['date'],split=r['split'],
                    target=float(r['target_price']),base=float(r['base_price']),prediction=float(r['predicted_price']),
                    residual=float(r['predicted_price'])-float(r['target_price'])))
    for artifact in sorted({r['artifact'] for r in trials}):
        info=load(OLD/artifact/'fit.json'); prep=load(OLD/artifact/'preprocessing.json'); details=info['details']
        trace=details['training_trace']; selection=details['inner_selection_trace']
        traces.append(dict(artifact=artifact,family=info['family'],seed=info['seed'],config=info['config']['id'],
            epochs=details['epochs'],parameters=details['parameters'],train_days=len(info['train_dates']),
            target_mean_bps=prep['target']['mean'],target_scale_bps=prep['target']['scale'],
            first_training_mse=trace[0]['train_normalized_mse'],last_training_mse=trace[-1]['train_normalized_mse'],
            inner_first_rmse=selection[0]['inner_tail_rmse'] if selection else '',
            inner_best_rmse=min(r['inner_tail_rmse'] for r in selection) if selection else ''))
    # Directly reconcile the two reported CNN numbers, not inferred from headline scores.
    ids=['common_dates__B_masked__morning__5m__CNN1D','full_history_5m__A_strict__morning__5m__CNN1D']
    comparison=[]
    for caseid in ids:
        c=next(c for c in cases if c['id']==caseid)
        with np.load(OLD/'cases'/caseid/'development_dataset.npz',allow_pickle=False) as f: d={k:f[k] for k in f.files}
        datasets[caseid]=d
        pp=[load(OLD/a/'preprocessing.json') for a in c['artifacts']]
        comparison.append(dict(case_id=caseid,train_dates=d['date'][d['split']=='train'].tolist(),
            validation_dates=d['date'][d['split']=='validation'].tolist(),config=c['selected_config'],
            epochs=[load(OLD/a/'fit.json')['details']['epochs'] for a in c['artifacts']],
            target_stats=[p['target'] for p in pp],validation_rmse=c['validation_rmse']))
    a,b=[datasets[k] for k in ids]; ia=a['split']=='validation'; ib=b['split']=='validation'
    assert a['date'][ia].tolist()==b['date'][ib].tolist()
    for key in ['base','y_price','dense','seq','extra']:
        assert np.allclose(a[key][ia],b[key][ib],equal_nan=True)
    gate_checks=[]
    for lock in locks:
        ep=lock['evidence']; n=lock['validation_days']
        passed=(lock['validation_rmse']<lock['naive_validation_rmse'] and
            all(s<lock['naive_validation_rmse'] for s in lock['per_seed_validation_rmse']) and
            all(h['days']>=2 and h['model_rmse']<h['naive_rmse'] for h in ep['validation_halves']) and
            all(h['days']>=2 and h['model_rmse']<h['naive_rmse'] for s in ep['per_seed_validation_halves'] for h in s['halves']))
        assert passed==ep['conservative_promotion_gate']
        assert (lock['recommendation']=='NAIVE')== (not passed)
        gate_checks.append(dict(protocol=lock['protocol'],policy=lock['policy'],target=lock['target_definition'],
                               passed=bool(passed),evidence=ep))
    builder=Builder(); rows=builder.build('full_history_5m','A_strict','5m','morning')
    tr=pack([r for r in rows if r['split']=='train']); va=pack([r for r in rows if r['split']=='validation'])
    prep=Preprocessor().fit(tr)
    z=(tr['y_bps']-prep.stats['target']['mean'])/prep.stats['target']['scale']
    assert np.allclose(prep.prices(z,tr['base']),tr['y_price'],rtol=0,atol=1e-10)
    state=json.dumps(prep.stats,sort_keys=True); prep.transform(va); assert state==json.dumps(prep.stats,sort_keys=True)
    actual_finite=all(np.isfinite(prep.transform(va)[k].numpy()).all() for k in ['dense','seq','extra'])
    assert actual_finite
    supplement=load(OLD/'supplementary_comparisons.json')
    for s in supplement:
        if s.get('augmented'):
            augmented=load(OLD/'cases'/s['augmented']/'candidate.json')
            primary=next(c for c in cases if c['id']==s['primary'])
            s.update(primary_train_rmse=primary['train_rmse'],augmented_train_rmse=augmented['train_rmse'],
                     primary_parameters=load(OLD/primary['artifacts'][0]/'fit.json')['details']['parameters'],
                     augmented_parameters=load(OLD/augmented['artifacts'][0]/'fit.json')['details']['parameters'])
    write(OUT/'old_selected_cases.csv',summaries); write(OUT/'old_daily_seed_errors.csv',daily)
    write(OUT/'old_trial_training_diagnostics.csv',traces)
    audit=dict(old_commit=load(OLD/'provenance.json')['commit'],current_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        gate_v2_correct=True,target_roundtrip_passed=True,train_only_preprocessing_passed=True,
        actual_validation_tensors_finite=True,cnn_comparison=comparison,
        same_validation_inputs_bases_targets_for_two_cnn_cases=True,
        supplemental=supplement,gate_checks=gate_checks,test_opened=False,
        bug_assessment='No demonstrated numerical or leakage bug affecting v1 scores. Original scaled-return MSE is valid but not exactly price-weighted MSE; no objective change in this study.',
        limitations='Evidence of small-cohort overfit; no independent holdout or proof of underfit; early-stop epochs vary by seed',
        old_artifact_hashes={p.relative_to(OLD).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in OLD.rglob('*') if p.is_file()})
    (OUT/'old_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    lines=['# ผลเดิมก่อนเริ่มรันใหม่','',
        'อ่าน artifacts/trials/predictions และ gate v2 จากไฟล์จริง; ไม่เปิด test',
        '', '| Protocol | Policy | Target | Model | Train/Val days | Train RMSE | Val RMSE | Naive Train/Val | Val skill % |',
        '|---|---|---|---|---|---:|---:|---|---:|']
    for s in summaries:
        lines.append(f"| {s['protocol']} | {s['policy']} | {s['target']} | {s['family']}-{s['interval']} | {s['train_days']}/{s['validation_days']} | {s['train_rmse']:.4f} | {s['validation_rmse']:.4f} | {s['naive_train_rmse']:.4f}/{s['naive_validation_rmse']:.4f} | {s['validation_skill_pct']:+.2f} |")
    lines+=['','## เหตุที่ CNN 2.3804 และ 2.5099 ต่างกัน',
        'ตรวจ arrays แล้ว validation dates, input, base และ target เท่ากันทุกค่า แต่ train มี 8 กับ 71 วัน',
        'common ใช้ fixed 120 epochs ทั้งสาม seed; full-history ใช้ train-tail early stopping ได้ 41/1/6 epochs',
        'width=8/LR=0.005/weight_decay=0.1 เท่ากัน แต่ fitted scalers/target stats และข้อมูลฝึกต่างกัน',
        'จึงเป็นผลของโมเดลที่ฝึกคนละประวัติ/วิธีเลือก epochs ไม่ใช่วัน validation คนละวัน; แยกผลแต่ละสาเหตุไม่ได้จากสองรันนี้',
        '', '## Gate และความไม่เสถียร',
        'Gate v2 ตรวจถูกต้อง: ต้องชนะ naive โดยรวม ทุก seed และทั้งสองช่วง โดยแต่ละช่วงมีอย่างน้อยสองวัน',
        'common strict เช้าแต่ละช่วงเหลือหนึ่งวัน และคะแนนรวมแย่กว่า naive',
        'common masked เช้า seed 2 = 4.0502 > naive 2.7928; ensemble ช่วงแรก 2.9719 > 2.7080',
        'full-history เช้า seed 0 ช่วงหลัง 2.9420 > naive 2.9155',
        'common masked บ่ายแม้ MLP5m ได้ 0.9212/0.7750 แต่ validation 3 วันแบ่ง 2+1 จึงไม่ผ่าน minimum-days',
        'full-history บ่ายที่เลือกด้วย CV คะแนนรวมไม่ชนะ naive และมี seed/ช่วงแพ้ตาม old_audit.json',
        '', '## หลักฐานสำหรับการปรับ',
        'MLP1m masked เช้า train 0.3557 vs naive 4.3732 แต่ val 4.1929 vs naive 2.7928 สอดคล้องกับ overfit',
        'บ่าย train เพียง 4 วัน โมเดล fit ใกล้ศูนย์ เช่น MLP5m continuous 0.0288 แต่ val 0.9212; ยังสรุป generalization ไม่ได้',
        'full-history CNN train 3.1206 vs naive 3.1911 ไม่ได้เป็นหลักฐาน underfit ที่แน่ชัด และ early-stop/seed ต่างกัน',
        'ตรวจ target roundtrip/scaler/window/gate แล้วไม่พบ bug ที่อธิบายคะแนนเดิม; ไม่ผ่อน gate',
        'ฟีเจอร์เสริมแย่ลงทั้งสี่กรณี แต่มีการเพิ่มมิติ/parameters/initialization ร่วมด้วย จึงยังระบุเหตุเชิงสาเหตุว่า feature ไม่มีประโยชน์ไม่ได้',
        '', 'จะทดลองเพียง baseline-anchored residual และ compact+output shrinkage ตามแผนที่บันทึกก่อนฝึก',
        'validation เดิมถูกใช้ซ้ำ ผลต่อไปไม่ใช่หลักฐานอิสระใหม่']
    (OUT/'OLD_RESULTS_AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(audit_passed=True,source_commit=audit['current_commit'],selected_cases=len(summaries),actual_old_trials=len(traces),
                         cnn_comparison=comparison,report=str(OUT/'OLD_RESULTS_AUDIT.md')),indent=2))

if __name__=='__main__':main()
