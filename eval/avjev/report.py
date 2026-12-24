"""Summarize matched clips only; overwritten modalities have no counterfactual gold."""
import json, sys, statistics
from pathlib import Path
data=json.loads(Path('batch.json').read_text())
excluded=json.loads(Path('excluded.json').read_text())
assert set(excluded).issubset({q["uid"] for r in data for q in r["items"]})
d=Path("results")/(sys.argv[1] if len(sys.argv)>1 else 'cpu')
modes=['text','audio','video','av','swap_audio','swap_video']
table={}
diffs=[]
for r in data:
    group={}
    for mode in modes:
        f=d/(r['id']+'-'+mode+'.json')
        if not f.exists(): continue
        b=json.loads(f.read_text())
        assert b['id']==r['id'] and b['mode']==mode
        assert len(b['rows'])==len(r['items'])
        for x,q in zip(b['rows'],r['items']):
            assert x['uid']==q['uid'] and x['gold']==q['gold'] and abs(sum(x['p'])-1)<1e-4
        group[mode]=b['rows']
        if 'single' in b:
            diffs.append((b['id'],mode,b['diff'],round(b['single']['total_ms']),round(b['total_ms'])))
    if len(group)==6:
        for j,q in enumerate(r['items']):
            if q['uid'] in excluded: continue
            table[q['uid']]={**{mode:group[mode][j] for mode in modes},'q':q}
print('clips',len(data),'saved',len(list(d.glob('*.json'))),'timing only',len(excluded),'paired questions',len(table))
for b in diffs:print('cached-vs-direct, direct/shared ms',*b)
for kind in ['all','Audio','Visual','Audio-Visual']:
    part=[v for v in table.values() if kind=='all' or v['q']['kind']==kind]
    if not part:continue
    print(kind,len(part))
    for mode in ['prior','text','audio','video','av','late']:
        def hit(v):
            if mode=='prior': a=v['q']['prior']
            elif mode=='late':
                probs=[x+y for x,y in zip(v['audio']['p'],v['video']['p'])]
                a=probs.index(max(probs))
            else:a=v[mode]['pred']
            return a==v['q']['gold']
        n=sum(hit(v) for v in part)
        print(mode,n,round(100*n/len(part),2))
    for mode in modes[4:]:
        count=sum(v[mode]['pred']!=v['av']['pred'] for v in part)
        tv=statistics.mean(sum(abs(x-y) for x,y in zip(v[mode]['p'],v['av']['p']))/2 for v in part)
        print(mode,'flips',count,'mean total variation',round(tv,4))
