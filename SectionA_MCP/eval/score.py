import asyncio
import json
from pathlib import Path
from app.run import run

base = Path('eval')
out = base/'output'
expected = json.loads((base/'expected.json').read_text())
source = base/'cases.jsonl'
source.write_text(''.join(json.dumps(dict(case_id=f'test-{i:03}',input=dict(text=row[0])),ensure_ascii=False)+'\n'
                          for i,row in enumerate(expected,1)))
asyncio.run(run(source,out))
checks = []
for i,(gold,raw) in enumerate(zip(expected,(out/'results.jsonl').read_text().splitlines(),strict=True),1):
    result = json.loads(raw)
    trace = [json.loads(s) for s in (out/'traces'/(result['case_id']+'.jsonl')).read_text().splitlines()]
    tools = {s['tool'] for s in trace if s['event']=='tool_call'}
    agents = {s['args']['to'] for s in trace if s['event']=='delegate' and s['agent']=='orchestrator_agent'}
    want_tools = {'invoice_list'}
    want_agents = set()
    ids = set()
    if i<=17:
        ids.add(f'INV-{i:03}')
        want_agents.add('extractor_agent')
        want_tools.update(['invoice_get_text','vendor_search'])
    if i<=16:
        want_agents.update(['matcher_agent','compliance_agent'])
        want_tools.update(['po_get','validate_gstin','check_line_tolerance','classify_exception'])
        if i!=15:
            ids.add(f'PO-{i:03}')
            want_tools.update(['po_lines','grn_by_po'])
            if i!=4:
                ids.add(f'GRN-{i:03}')
                want_tools.add('grn_lines')
        if i==14:
            ids.add('GRN-014B')
    a = result['final_answer']
    if len(gold)>2:
        correct = result['status']=='answered' and [a.get(k) for k in
            ('match_status','exception_codes','payable_amount_inr','tax_type','gstin_valid')]==gold[1:] and 0<len(a['exception_note'].split())<=100
    else:
        correct = result['status']==gold[1] and bool(a.get('reason' if gold[1]=='abstained' else 'question'))
    checks.append(dict(case_id=result['case_id'],answer=correct,sub_agent=agents==want_agents,
                       tool_choice=tools==want_tools,citation=set(result['citations'])==ids))
scores = {k+'_accuracy':sum(c[k] for c in checks)/len(checks) for k in ('answer','sub_agent','tool_choice','citation')}
scores['correct_abstained'] = sum(c['answer'] for c,g in zip(checks,expected) if g[1]=='abstained')
print(scores)
(base/'results.json').write_text(json.dumps(dict(**scores,cases=checks),indent=2))
if scores['answer_accuracy']!=1:
    raise SystemExit(1)
