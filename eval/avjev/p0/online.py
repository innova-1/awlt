"""Freeze cutoffs on the original 32 clips. Route new clips independently."""
import argparse, hashlib, json, os, socket, subprocess, sys, time
from pathlib import Path
import acquire as a
import queue_p0 as q

OUT=Path('online')
PILOT=Path('../v3')
def fit():
    excluded=set(json.loads((PILOT/'excluded.json').read_text()))
    ids=[r['id'] for r in json.loads((PILOT/'batch.json').read_text())]
    assert len(ids)==32 and not set(ids).intersection(r['id'] for r in a.ROWS)
    limits={}
    for mode in ['audio','video']:
        scores=[]
        for i in ids:
            x=json.loads((PILOT/'results/cuda'/f'{i}-{mode}.json').read_text())
            score=sum(1-max(z['p']) for z in x['rows'] if z['uid'] not in excluded)
            scores.append(score)
        scores.sort(reverse=True)
        assert scores[7]>scores[8]
        limits[mode]=(scores[7]+scores[8])/2
    return limits

def execute():
    limits=json.loads((OUT/'cutoffs.json').read_text())
    assert limits==fit()
    a.init('cuda')
    with a.torch.inference_mode():
        a.forward(a.ROWS[0],'av',{'audio':bytes(32000*4),'video':bytes(168*224*3*4)},[],a.e.sync())
        for row in a.ROWS[192:]:
            target=OUT/(row['id']+'.json')
            if target.exists():continue
            res={}
            order=['audio','video','av']
            shift=row['index']%3
            for key in order[shift:]+order[:shift]:
                start=a.e.sync()
                buf={}
                first=a.timed(row,key,buf)
                use=key!='av' and a.risk(first)>limits[key]
                extra=a.timed(row,'av',buf) if use else None
                elapsed=1000*(a.e.sync()-start)
                assert len(first['reads'])==(2 if key=='av' else 1)
                if use:assert [s['track'] for s in extra['reads']]==(['a'] if key=='video' else ['v'])
                res[key]=dict(initial=first,supplement=extra,ms=elapsed)
            a.e.put(target,dict(id=row['id'],data=res,limits=limits,host=socket.gethostname(),
                    run=os.environ.get('AWLT_RUN_DIR'),device=a.torch.cuda.get_device_name()))
            print('complete',row['index'],row['id'],flush=True)
    report()
    (OUT/'DONE').write_text('64')

def report():
    records=[json.loads((OUT/(r['id']+'.json')).read_text()) for r in a.ROWS[192:]]
    for mode in ('video','audio','av'):
        times=[]; hits=n=used=0
        for row,item in zip(a.ROWS[192:],records):
            assert row['id']==item['id']
            z=item['data'][mode]
            used+=int(z['supplement'] is not None)
            times.append(z['ms'])
            preds=(z['supplement'] or z['initial'])['rows']
            assert len(preds)==len(row['items'])
            for p,r in zip(preds,row['items']):
                assert p['uid']==r['uid'] and p['gold']==r['gold']
                hits+=int(p['pred']==r['gold']);n+=1
        print(mode,'added/64',used,'hits/n',hits,n,'total seconds',round(sum(times)/1000,2),
              'P95 seconds',round(sorted(times)[60]/1000,3),flush=True)

def watch():
    OUT.mkdir(exist_ok=True)
    limits=fit()
    print('pilot cutoffs',limits,flush=True)
    (OUT/'cutoffs.json').write_text(json.dumps(limits))
    revision=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    for t in range(840):
        if (OUT/'DONE').exists() or Path('STOP').exists():return
        if not any(a.pending(i) for i in range(8)):
            jobs=[json.loads(f.read_text()) for f in (q.ROOT/'runs').glob('*-avp0-online-gpu-*/run.json')]
            if len(jobs)>=2:raise RuntimeError('inspect online job logs')
            busy=any(x['state'] in ['运行中','启动中','待核查'] for x in jobs)
            try:
                card=None if busy else q.find_gpu()
                if card is not None:
                    subprocess.run([sys.executable,str(q.ROOT/'exp.py'),'start','--name','avp0-online-gpu',
                        '--title','独立事件阈值，双向补读和全开重测 64 段','--gpu',card,
                        '--version',revision,'--cwd',str(Path.cwd()),'--result','online','--',
                        'env','OMP_NUM_THREADS=3','HF_HUB_OFFLINE=1','TOKENIZERS_PARALLELISM=false',
                        q.PY,'-Bu','online.py','--execute'],check=True)
                    return
            except (OSError,subprocess.SubprocessError) as problem:print(problem,flush=True)
        if t%20==0:print('waiting main blocks or idle card',t,flush=True)
        time.sleep(55)
    raise TimeoutError('no idle card after batch experiments')
if __name__=='__main__':
    op=argparse.ArgumentParser()
    op.add_argument('action',nargs='?',choices=['fit','watch','report'],default='fit')
    op.add_argument('--execute',action='store_true')
    cli=op.parse_args()
    if cli.execute:execute()
    elif cli.action=='watch':watch()
    elif cli.action=='report':report()
    else:print(fit())
