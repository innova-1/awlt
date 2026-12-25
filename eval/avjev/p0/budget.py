"""Budget ablations for the predeclared 32-clip blocks. No modeled wall-clock speedups."""
import argparse,math,json,time,statistics,hashlib,random
from pathlib import Path
batch=json.loads(Path('batch.json').read_text())
digest=hashlib.sha256(Path('batch.json').read_bytes()).hexdigest()
def calc(blocks):
    output={}
    for mode in ('audio','video'):
        groups=[]
        flips=0
        for k in blocks:
            records=[json.loads(Path(f'results/{k}-{m}.json').read_text()) for m in [mode,'av']]
            assert all(r['batch']==digest for r in records)
            single,both=records
            group=[]
            for clip in batch[32*k:32*k+32]:
                i=clip['id']
                xs=single['first'][i]['rows']
                ys=both['first'][i]['rows']
                assert len(xs)==len(ys)==len(clip['items'])
                for x,y,q in zip(xs,ys,clip['items']):
                    assert x['uid']==y['uid']==q['uid'] and x['gold']==y['gold']==q['gold']
                if i in single['updates']:
                    flips+=sum(a['pred']!=b['pred'] for a,b in zip(single['updates'][i]['rows'],ys))
                ps=[sorted(r['p'],reverse=True) for r in xs]
                risks=[1-p[0] for p in ps]
                score={'sum':sum(risks),'mean':statistics.mean(risks),'count':len(xs),
                       'margin':statistics.mean(1-p[0]+p[1] for p in ps),
                       'entropy':statistics.mean(-sum(v*math.log(max(v,1e-20)) for v in p)/math.log(len(p)) for p in ps)}
                hit=lambda rows:sum(r['pred']==r['gold'] for r in rows)
                group.append((i,score,hit(ys)-hit(xs)))
            assert {r[0] for r in sorted(group,key=lambda r:(-r[1]['sum'],r[0]))[:8]}==set(single['updates'])
            groups.append(group)
        runs={}
        for num in (0,4,8,16,24,32):
            results={}
            for name in ('sum','mean','margin','entropy','count','oracle'):
                results[name]=sum(r[2] for g in groups for r in sorted(g,key=lambda x:(-(x[2] if name=='oracle' else x[1][name]),x[0]))[:num])
            results['random_mean']=sum(r[2] for g in groups for r in g)*num/32
            rng=random.Random(20261225)
            random_gains=sorted(sum(r[2] for g in groups for r in rng.sample(g,num)) for _ in range(2000))
            results['random_range']=[random_gains[49],random_gains[1949]]
            runs[num]=results
        output[mode]={'replay_disagreements':flips,'gains_by_clips_per_32':runs}
        print(mode,'25%',runs[8],'replay discrepancies',flips,flush=True)
    return {'blocks':blocks,'data':output}
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--follow',action='store_true')
    opt=cli.parse_args()
    last=[]
    for _ in range(960):
        now=[k for k in range(8) if all(Path(f'results/{k}-{m}.json').is_file() for m in ['audio','video','av'])]
        if now and now!=last:
            print('blocks',now,flush=True)
            obj=calc(now)
            p=Path('budget.tmp')
            p.write_text(json.dumps(obj,indent=2))
            p.replace('budget.json')
            last=now
        if len(now)==8 or not opt.follow:return
        time.sleep(45)
    raise TimeoutError('remaining blocks did not finish within 12 hours')
if __name__=='__main__':main()
