from predict import rows,parse,KEYS
from pathlib import Path
import json
def score(gold,raw):
    assert len(gold)==len(raw)>0
    valid=exact=tp=fp=fn=0
    errors=[]
    for r,s in zip(gold,raw):
        assert r['id']==s['id']
        y=r['output']
        p=parse(s['raw'])
        valid+=p is not None
        exact+=p==y
        if p!=y:
            diff={k:[y[k],p[k]] for k in KEYS if p[k]!=y[k]} if p else {'invalid reply':s['raw'],'expected':y}
            errors.append((r['id'],r['input'],diff))
        for k,v in y.items():
            z=p[k] if p else None
            tp+=v is not None and z==v
            fp+=z is not None and z!=v
            fn+=v is not None and z!=v
    n=len(gold)
    return (valid/n,2*tp/max(1,2*tp+fp+fn),exact/n),errors
def build():
    gold=rows('data/test.jsonl')
    review=json.loads(Path('data/review/review.json').read_text())
    assert len(review)==100
    text=Path('docs/method.md').read_text()+'\n\n'+Path('data/review/review_summary.txt').read_text()
    text+='\n\n## Results\n\n|Model|Valid JSON (schema)|Field F1|Exact match|\n|---|---:|---:|---:|\n'
    mistakes=[]
    for name in ['base','tuned']:
        metrics,errors=score(gold,rows('results/predictions/'+name+'.raw'))
        text+='|'+name+'|'+'|'.join(f'{v:.2%}' for v in metrics)+'|\n'
        mistakes=[(name,*e) for e in errors]+mistakes
    print(text.split('## Results')[-1])
    text+='\nValidation loss after training = '+Path('results/training/validation_loss.json').read_text()+'\n\n![Training loss](results/training/loss.png)\n\n## Error analysis\n'
    notes=Path('results/analysis.json')
    saved=json.loads(notes.read_text()) if notes.exists() else {}
    chosen=set()
    for model,i,s,diff in mistakes:
        if i in chosen: continue
        chosen.add(i)
        detail=f'### {model} / {i}\n\n{s}\n\nDifferences (expected, predicted) or invalid reply\n\n```json\n'+json.dumps(diff,ensure_ascii=False,indent=2)+'\n```\n'
        print(detail)
        key=model+i+json.dumps(diff)
        if key not in saved:
            why=''
            while not why: why=input('Which clue did the model miss? Explain the error using the scan. ').strip()
            saved[key]=why
            notes.write_text(json.dumps(saved,ensure_ascii=False))
        text+='\n'+detail+'\n'+saved[key]+'\n'
        if len(chosen)==5: break
    if len(chosen)<5: text+='\nOnly '+str(len(chosen))+' distinct incorrect examples were available.\n'
    if Path('docs/repo.txt').exists(): text+='\n## Adapter\n\n'+Path('docs/repo.txt').read_text()+'\n'
    Path('README.md').write_text(text)

if __name__ == "__main__":
    build()
