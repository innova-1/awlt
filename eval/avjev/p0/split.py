"""P0 ingest: split by stream copy only, no decoded or neural features stored."""
from pathlib import Path
import json, hashlib, time, subprocess as sp, os
S=Path('streams')
I=Path('ingress')
def call(*a):
    return sp.check_output(a,timeout=100)
def split(meta):
    i=meta['id']
    path=I/(i+'.mp4')
    assert path.stat().st_size==meta['size'] and hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256'],i
    info=json.loads(call('ffprobe','-v','error','-show_streams','-of','json',str(path)))
    tracks={t['codec_type']:t for t in info['streams']}
    da,dv=[float(tracks[k]['duration']) for k in ['audio','video']]
    assert 4<=min(da,dv)<=122 and abs(da-dv)<1 and all(abs(float(tracks[k].get('start_time',0)))<.25 for k in ('audio','video')), (i,da,dv)
    n=int(min(da,dv)+.02)//2*2
    for k in ('a','v'):
        dst=S/(i+'.'+k+'.mp4')
        call('ffmpeg','-nostdin','-y','-v','error','-i',str(path),'-map','0:'+k+':0','-c','copy',str(dst))
        assert dst.stat().st_size>1000
    tmp=S/(i+'.partial')
    tmp.write_text(json.dumps(dict(meta,seconds=n,durations=[da,dv])))
    tmp.replace(S/(i+'.json'))
if __name__=='__main__':
    batch=json.loads(Path('batch.json').read_text())
    ids={r['id'] for r in batch}
    assert len(ids)==256 and sum(len(r['items']) for r in batch)==1307
    old=set(json.loads(Path('prior_hashes.json').read_text()))
    print("start ingest",len(ids))
    for tick in range(1080):
        seen=set(old)
        metas={}
        for f in I.glob("check-*.json"):
            try: items=json.loads(f.read_text(encoding='utf-8-sig'))
            except json.JSONDecodeError: continue
            for item in items:
                i=item['id']
                assert i in ids and metas.setdefault(i,item)==item
        for i,meta in metas.items():
            assert meta['sha256'] not in seen, i
            seen.add(meta['sha256'])
            dst=S/(i+'.json')
            if not dst.exists():
                split(meta)
                print("ready",i,flush=True)
            else: assert json.loads(dst.read_text())['sha256']==meta['sha256']
        if len(metas)==256:
            print("verified",len(metas)); break
        if tick%6==0:print('checked',len(metas),flush=True)
        time.sleep(7)
    else:raise RuntimeError(sorted(ids-set(metas)))
