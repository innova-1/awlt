"""Matched-block report; track reads are measured, not imputed."""
import json,random,statistics as st,math,hashlib,collections
from pathlib import Path
batch=json.loads(Path('batch.json').read_text())
digest=hashlib.sha256(Path('batch.json').read_bytes()).hexdigest()
blocks=[]
times=collections.defaultdict(list)
reads=collections.Counter()
timing=collections.defaultdict(list)
def hit(x):return int(x["gold"]==x["pred"])
def gap(x):return sum(1-max(r['p']) for r in x['rows'])
def quant(a,q):return sorted(a)[math.ceil(q*len(a))-1]
for k in range(8):
    m=['audio','video','av']
    paths=[Path('results')/f'{k}-{key}.json' for key in m]
    if not all(f.exists() for f in paths):continue
    files={key:json.loads(f.read_text()) for key,f in zip(m,paths)}
    subset=batch[32*k:32*k+32]
    keys={r['id'] for r in subset}
    for mode,x in files.items():
        assert x['batch']==digest and x['mode']==mode and set(x['first'])==keys
        assert len(x['updates'])==(0 if mode=='av' else 8)
        if mode!='av':
            assert set(x['updates'])==set(sorted(keys,key=lambda i:(-gap(x['first'][i]),i))[:8])
        for kind in ['first','updates']:
            target=('a' if mode=='video' else 'v') if kind=='updates' else ('av' if mode=='av' else mode[0])
            for r in x[kind].values():
                assert ''.join(s['track'] for s in r['reads'])==target
                reads[mode]+=len(r['reads'])
        times[mode].append(x['wall_ms']/1000)
        for i,v in x['first'].items():
            timing[mode].append((v['wall_ms']+x['updates'].get(i,{}).get('wall_ms',0))/1000)
    cases=[]
    for r in subset:
        i=r['id']; d={}; kind={}
        for mode in m:
            for label,src in [(mode,files[mode]['first'][i]),(mode+'+',files[mode]['updates'].get(i,files[mode]['first'][i]))]:
                assert len(src['rows'])==len(r['items'])
                d[label]=[]
                for a,b in zip(src['rows'],r['items']):
                    assert (a['uid'],a['gold'])==(b['uid'],b['gold']) and abs(sum(a['p'])-1)<1e-4 and a['pred']==a['p'].index(max(a['p']))
                    d[label].append(hit(a))
                if label==mode:
                    d[mode+'risk']=gap(src)
        d['id']=i
        d['kinds']=[a['kind'] for a in r['items']]
        cases.append(d)
    blocks.append(cases)
    print('block',k,files['av']['host'],[sum(sum(d[a]) for d in cases) for a in ('audio','audio+','video','video+','av')],sum(len(d['av']) for d in cases))
clips=sum(blocks,[])
if not clips:raise SystemExit('waiting for complete groups')
N=sum(len(r['av']) for r in clips)
print('clips',len(clips),'n',N)
for mode in ['audio','audio+','video','video+','av']:
    total=sum(sum(d[mode]) for d in clips)
    print(mode,total,round(100*total/N,2))
for kind in ['Audio','Visual','Audio-Visual']:
    ix=[(d,i) for d in clips for i,t in enumerate(d['kinds']) if t==kind]
    print(kind,len(ix),*[sum(d[m][i] for d,i in ix) for m in ['audio','audio+','video','video+','av']])
for mode in ['audio','video','av']:
    print(mode,'all sec',round(sum(times[mode]),2),'per clip mean,p50,p95',*[round(v,3) for v in (sum(times[mode])/len(clips),st.median(timing[mode]),quant(timing[mode],.95))],'reads',reads[mode])
    if mode=='av':continue
    paired=[b-a for d in clips for a,b in zip(d[mode],d[mode+'+'])]
    rand=0; oracle=0
    for block in blocks:
        gains=[sum(d['av'])-sum(d[mode]) for d in block]
        rand+=sum(gains)*.25; oracle+=sum(sorted(gains,reverse=True)[:8])
    print(mode,'->AV corrected/harmed',paired.count(1),paired.count(-1),'uniform expected gain',rand,'oracle gain',oracle,
          'vs AV % time',round(100*(sum(times[mode])/sum(times['av'])-1),2))
