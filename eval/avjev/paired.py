"""Complete-case, clip-paired analysis for the exact E1 pilot."""
import json, random
from pathlib import Path
from collections import Counter

def analyze():
    source=json.loads(Path("batch.json").read_text())
    exclude=json.loads(Path("excluded.json").read_text())
    assert len(source)==32 and len(exclude)==4
    grouped=[]
    byuid=set()
    kinds=['Audio','Visual','Audio-Visual']
    perf=[]
    for clip in source:
        modes=['text','audio','video','av','swap_audio','swap_video']
        data={m:json.loads((Path("results/cuda")/(clip['id']+'-'+m+'.json')).read_text()) for m in modes}
        assert all(v['mode']==m and v['id']==clip['id'] and len(v['rows'])==len(clip['items']) for m,v in data.items())
        assert all(data[m]['donor']==source[clip['index']^1]['id'] for m in modes[4:])
        av=data['av']
        if 'single' in av:
            perf.append([av['id'],av['single']['total_ms'],av['total_ms'],av['diff']['flips']])
        samples=[]
        for j,q in enumerate(clip['items']):
            assert q['uid'] not in byuid
            byuid.add(q['uid'])
            if q['uid'] in exclude:continue
            z={m:data[m]['rows'][j] for m in modes}
            assert all(r['gold']==q['gold'] and r['uid']==q['uid'] and
                       len(r['p'])==len(q['choices']) and abs(sum(r['p'])-1)<1.e-4 and
                       r['pred']==r['p'].index(max(r['p'])) for r in z.values())
            s=[x+y for x,y in zip(z['audio']['p'],z['video']['p'])]
            sample={m:int(z[m]['pred']==q['gold']) for m in modes[:4]}
            sample.update(kind=q['kind'],late=int(s.index(max(s))==q['gold']),prior=int(q['prior']==q['gold']))
            for m in ('audio','video'):
                sample[m+'_risk']=1-max(z[m]['p'])
            for m in modes[4:]:
                sample[m]=int(z[m]['pred']!=z['av']['pred'])
            samples.append(sample)
        grouped.append(samples)
    assert len(byuid)==177 and set(exclude)<=byuid
    rows=sum(grouped,[])
    assert len(rows)==173 and len(perf)==3
    print('clip | independent/shared forward ms | flips',perf)
    print('type n prior text audio video late av swap_audio_flips swap_video_flips')
    for kind in ['all']+kinds:
        part=[q for q in rows if kind=='all' or q['kind']==kind]
        print(kind,len(part),*[sum(q[m] for q in part) for m in ('prior','text','audio','video','late','av','swap_audio','swap_video')])
    # Clip-level resampling, no artificial independence for multiple questions of one clip.
    for base in ('audio','video','late','text'):
        rng=random.Random(1224)
        agg=[(sum(q['av']-q[base] for q in g),len(g)) for g in grouped]
        diff=Counter(q['av']-q[base] for q in rows)
        boots=[]
        for _ in range(10000):
            draw=rng.choices(agg,k=len(agg))
            boots.append(100*sum(d[0] for d in draw)/sum(d[1] for d in draw))
        boots.sort()
        print('AV vs',base,'corrected',diff[1],'harmed',diff[-1],'delta pp and descriptive clip CI',
              *[round(v,2) for v in [100*(diff[1]-diff[-1])/len(rows),boots[249],boots[9749]]])
    # Offline proxy for a budget of eight whole clips. Never select deployed cases using labels.
    for mode in ('audio','video'):
        gain=[sum(q['av']-q[mode] for q in g) for g in grouped]
        risk=[sum(q[mode+'_risk'] for q in g) for g in grouped]
        chosen=sorted(range(len(grouped)),key=lambda i:(-risk[i],i))[:8]
        print(mode,'-> AV, budget 8/32, net correct: risk',sum(gain[i] for i in chosen),
              'expected uniform',sum(gain)/4,'label oracle',sum(sorted(gain,reverse=True)[:8]),
              'positive/negative clips',sum(x>0 for x in gain),sum(x<0 for x in gain))
if __name__=="__main__":analyze()
