"""Audit timestamp gaps only; not a dataset/model builder. Never opens sealed_test.

Run from repo root: python -B kbank/task1_session/common/gap_policy_review/audit_development_gaps.py
Raw OHLCV values and development/test label files are not inspected.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta
import csv
import hashlib
import json

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent
ROOT = HERE.parents[3]
POLICY = json.loads((HERE/'policy_proposal.json').read_text(encoding='utf-8'))
STOP = POLICY['test_start_exclusive']
BASELINE = ['README.md','DATA_CONTRACT.md','REVIEW_REPORT.md','block_quality.csv',
            'review_rows.csv','cross_frequency_checks.csv','split_manifest.csv','sample_counts.csv','audit_manifest.json']
BASE_HASHES = {p:hashlib.sha256((COMMON/p).read_bytes()).hexdigest() for p in BASELINE}

def read_development(name, date_key='target_date'):
    records=[]
    with (COMMON/name).open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            if r[date_key] >= STOP:
                continue
            records.append(r)
    return records

blocks = read_development('block_quality.csv')
review = read_development('review_rows.csv')
manifest = read_development('split_manifest.csv')
assert all(r['split'] in ['train','validation'] for r in manifest)
assert all(r['proposed_split'] in ['train','validation'] for r in review)
splits = {r['target_date']:r['split'] for r in manifest}
source_times, source_lines = {}, {}
for iv in ['1m','5m']:
    times, lines = set(), {}
    with (ROOT/f'data/KBANK_{iv}.csv').open(encoding='utf-8', newline='') as f:
        for line,r in enumerate(csv.DictReader(f),2):
            # Inspect only date before accessing any timestamp or value beyond the development horizon.
            if r['datetime'][:10] >= STOP:
                continue
            t=datetime.fromisoformat(r['datetime'])
            times.add(t)
            lines[t]=line
    source_times[iv], source_lines[iv] = times, lines

def write(name, records):
    assert records
    with (HERE/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

metrics, runs = [], []
for b in blocks:
    iv=b['interval']; step=timedelta(minutes=1 if iv=='1m' else 5)
    n=int(b['expected_bars']); split=splits[b['target_date']]
    info=dict(target_date=b['target_date'],split=split,interval=iv,block=b['block'],reference_date=b['reference_date'],
              expected_slots=n,observed_slots=int(b['observed_bars']),missing_slots='',missing_ratio='',
              missing_minutes='',longest_run_slots='',longest_run_minutes='',leading_missing_slots='',
              middle_missing_slots='',trailing_missing_slots='',gap_position='',
              covered_by_5m_missing_slots='',uncovered_by_5m_missing_slots='',coverage_note='',
              strict_input_pass=False,masked_input_pass=False,masked_reasons='',policy_status=POLICY['status'])
    if not b['start']:
        info.update(gap_position='REFERENCE_DAY_UNAVAILABLE',masked_reasons='REFERENCE_DAY_UNAVAILABLE',
                    coverage_note='No reference window; not counted as observed missing minutes')
        metrics.append(info)
        continue
    start,end=datetime.fromisoformat(b['start']),datetime.fromisoformat(b['end_exclusive'])
    assert start.date().isoformat()<STOP and end.date().isoformat()<STOP
    grid=[start+i*step for i in range(n)]
    observed=[t in source_times[iv] for t in grid]
    assert sum(observed)==int(b['observed_bars'])
    absent=[i for i,v in enumerate(observed) if not v]
    expected_absent={datetime.fromisoformat(x) for x in b['missing_timestamps'].split(';') if x}
    assert {grid[i] for i in absent}==expected_absent
    gap_runs=[]
    for i in absent:
        if gap_runs and i==gap_runs[-1][-1]+1:
            gap_runs[-1].append(i)
        else:
            gap_runs.append([i])
    lead=next((i for i,v in enumerate(observed) if v),n)
    tail=next((i for i,v in enumerate(reversed(observed)) if v),n)
    middle=max(0,len(absent)-lead-tail) if any(observed) else 0
    covered=0
    for indices in gap_runs:
        five_starts=set(); covered_slots=0
        for i in indices:
            t=grid[i]; ft=t.replace(minute=t.minute//5*5,second=0,microsecond=0)
            if ft in source_times['5m'] and ft+timedelta(minutes=5)<=end:
                covered_slots+=1
                five_starts.add(ft)
        covered+=covered_slots
        position='entire_block' if len(indices)==n else 'leading' if indices[0]==0 else 'trailing' if indices[-1]==n-1 else 'middle'
        runs.append(dict(target_date=b['target_date'],split=split,interval=iv,block=b['block'],reference_date=b['reference_date'],
                         run_start=grid[indices[0]].isoformat(),run_end_exclusive=(grid[indices[-1]]+step).isoformat(),
                         missing_slots=len(indices),missing_minutes=len(indices)*int(step.total_seconds()/60),position=position,
                         covered_missing_slots_by_5m=covered_slots,uncovered_missing_slots_by_5m=len(indices)-covered_slots,
                         covering_5m_starts=';'.join(t.isoformat() for t in sorted(five_starts)),
                         covering_5m_source_lines=';'.join(str(source_lines['5m'][t]) for t in sorted(five_starts)),
                         evidence_limit='5m existence only; cannot identify absent 1m trade, OHLCV or zero-volume cause'))
    total_minutes=len(absent)*int(step.total_seconds()/60)
    longest=max((len(r) for r in gap_runs),default=0)*int(step.total_seconds()/60)
    reasons=[]
    if b['offgrid_timestamps']: reasons.append('OFFGRID_TIMESTAMP')
    if not observed[0]: reasons.append('FIRST_SLOT_NOT_OBSERVED')
    if not observed[-1]: reasons.append('LAST_SLOT_NOT_OBSERVED')
    if total_minutes>POLICY['B_masked']['max_missing_minutes_per_60_minute_block']: reasons.append('MISSING_BUDGET_GT_5_MINUTES')
    if longest>POLICY['B_masked']['max_consecutive_missing_minutes']: reasons.append('CONSECUTIVE_GAP_GT_5_MINUTES')
    positions=';'.join(x for x,c in [('leading',lead),('middle',middle),('trailing',tail)] if c) or 'none'
    info.update(missing_slots=len(absent),missing_ratio=len(absent)/n,missing_minutes=total_minutes,
                longest_run_slots=max((len(r) for r in gap_runs),default=0),longest_run_minutes=longest,
                leading_missing_slots=lead,middle_missing_slots=middle,trailing_missing_slots=tail,gap_position=positions,
                covered_by_5m_missing_slots=covered,uncovered_by_5m_missing_slots=len(absent)-covered,
                coverage_note='Diagnostic only; 5m cannot reconstruct absent 1m bars or establish no trades',
                strict_input_pass=b['quality_flag']=='COMPLETE_GRID',masked_input_pass=not reasons,
                masked_reasons=';'.join(reasons) or 'PASS')
    metrics.append(info)

index={(r['target_date'],r['interval'],r['block']):r for r in metrics}
review_index={(r['target_date'],r['round'],r['interval']):r for r in review}
eligibility=[]
for original in manifest:
    ivs=original['intervals'].split(';')
    date,rnd=original['target_date'],original['round']
    required=['P'] if rnd=='morning' else ['P','M']
    for policy in ['A_strict','B_masked']:
        failures=[]
        for iv in ivs:
            row=review_index[date,rnd,iv]
            # Preserve all original base/target/cross-frequency guards; relax input gaps only.
            non_input=[s for s in row['exclusion_reasons'].split(';') if s and not s.startswith(('P_','M_'))]
            failures.extend(iv+':'+s for s in non_input)
            field='strict_input_pass' if policy=='A_strict' else 'masked_input_pass'
            for block in required:
                q=index[date,iv,block]
                if not q[field]:
                    failures.append(iv+':'+block+':'+(q['masked_reasons'] if policy=='B_masked' else 'STRICT_GRID_NOT_COMPLETE'))
        accepted=not failures
        if policy=='A_strict':
            assert accepted==(original['data_eligible']=='True'), (date,rnd,original['protocol'])
        eligibility.append(dict(protocol=original['protocol'],target_date=date,round=rnd,split=original['split'],policy=policy,
                                data_eligible=accepted,reason='PASS_INPUT_AND_ORIGINAL_BASE_TARGET_GUARDS' if accepted else '|'.join(failures),
                                ann_eligible=accepted,cnn_eligible=accepted,policy_status=POLICY['status'],
                                builder_ready=False,afternoon_target_selected=''))
counts=[]
for protocol in ['common_dates','full_history_1m','full_history_5m']:
    for rnd in ['morning','afternoon']:
        for split in ['train','validation']:
            for policy in ['A_strict','B_masked']:
                group=[r for r in eligibility if r['protocol']==protocol and r['round']==rnd and r['split']==split and r['policy']==policy]
                counts.append(dict(protocol=protocol,round=rnd,split=split,policy=policy,candidate_days=len(group),
                                   accepted_days=sum(r['data_eligible'] for r in group),rejected_days=sum(not r['data_eligible'] for r in group),
                                   policy_status=POLICY['status']))
summary=[]
for iv in ['1m','5m']:
    for block in ['P','M']:
        group=[r for r in metrics if r['interval']==iv and r['block']==block]
        available=[r for r in group if r['missing_slots']!='']
        holes=[r for r in available if r['missing_slots']>0]
        summary.append(dict(interval=iv,block=block,candidate_blocks=len(group),reference_unavailable=len(group)-len(available),
                            incomplete_available_blocks=len(holes),missing_slots=sum(r['missing_slots'] for r in available),
                            max_missing_ratio=max((r['missing_ratio'] for r in available),default=0),
                            longest_gap_minutes=max((r['longest_run_minutes'] for r in available),default=0),
                            leading_missing_slots=sum(r['leading_missing_slots'] for r in available),
                            middle_missing_slots=sum(r['middle_missing_slots'] for r in available),
                            trailing_missing_slots=sum(r['trailing_missing_slots'] for r in available),
                            missing_slots_covered_by_5m=sum(r['covered_by_5m_missing_slots'] for r in available)))

write('block_gaps_train_validation.csv',metrics)
write('gap_runs_train_validation.csv',runs)
write('gap_summary_train_validation.csv',summary)
write('policy_eligibility_train_validation.csv',eligibility)
write('sample_counts_train_validation.csv',counts)
assert all(r['target_date']<STOP for r in metrics+runs+eligibility)
assert all(r['ann_eligible']==r['cnn_eligible'] for r in eligibility)
assert all(not r['builder_ready'] and not r['afternoon_target_selected'] for r in eligibility)
assert len(metrics)==184 and len(runs)==73 and len(eligibility)==428 and len(counts)==24
for q in metrics:
    if q['missing_slots']!='':
        assert q['leading_missing_slots']+q['middle_missing_slots']+q['trailing_missing_slots']==q['missing_slots']
        assert q['covered_by_5m_missing_slots']+q['uncovered_by_5m_missing_slots']==q['missing_slots']
        assert not q['strict_input_pass'] or q['masked_input_pass']
for r in eligibility:
    assert r['split']==splits[r['target_date']]
    if r['policy']=='A_strict' and r['data_eligible']:
        peer=next(s for s in eligibility if s['protocol']==r['protocol'] and s['target_date']==r['target_date']
                  and s['round']==r['round'] and s['policy']=='B_masked')
        assert peer['data_eligible']
assert all(hashlib.sha256((COMMON/p).read_bytes()).hexdigest()==h for p,h in BASE_HASHES.items())
audit=dict(status=POLICY['status'],scope='train_and_validation_only',sealed_test_opened=False,
           label_files_opened=False,raw_values_inspected='datetime before 2026-10-21 only; no OHLCV',
           strict_baseline_hashes=BASE_HASHES,strict_eligibility_reproduced=True,split_unchanged=True,
           gap_position_counts_reconcile=True,strict_days_subset_of_masked_days=True,
           masks_shared_by_ann_cnn=True,no_model_fit_or_scores=True,test_policy_evaluated=False,
           policy_sha256=hashlib.sha256((HERE/'policy_proposal.json').read_bytes()).hexdigest(),
           output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.csv')})
(HERE/'audit_manifest.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(summary=summary,counts=counts),indent=2))
