"""Frozen direct scoring. A new acquisition pass actually opens the missing track."""
from pathlib import Path
import os, json, time, random, subprocess as sp, argparse, socket, hashlib
S=Path('streams')
R=Path('results')
ROWS=json.loads(Path("batch.json").read_text())
assert len(ROWS)==256
def read(r,mode):
    i=r['id']
    meta=json.loads((S/(i+'.json')).read_text())
    n=meta['seconds']
    tag='a' if mode=='audio' else 'v'
    src=S/(i+'.'+tag+'.mp4')
    args=['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-i',str(src),'-filter_threads','1']
    start=time.perf_counter()
    if mode=='audio':
        args+=['-vn','-ac','1','-ar','16000','-t',str(n),'-f','s16le','-']
    else:
        args+=['-an','-vf','fps=1,scale=224:168:force_original_aspect_ratio=decrease,pad=224:168:(ow-iw)/2:(oh-ih)/2','-pix_fmt','rgb24','-frames:v',str(n),'-f','rawvideo','-']
    raw=sp.check_output(args,timeout=130)
    if mode=='audio':
        assert abs(len(raw)-n*32000)<=1600 and any(raw), (i,n,len(raw))
        raw=raw[:n*32000].ljust(n*32000,b'\0')
    else:assert len(raw)==n*168*224*3,(i,n,len(raw))
    return raw,dict(track=tag,size=src.stat().st_size,ms=1000*(time.perf_counter()-start))
def init(device):
    global e,torch,np
    import evaluate as e
    import torch, numpy as np
    e.dev=device
    e.p=e.processor()
    letters=[e.p.tokenizer.encode(c,add_special_tokens=False) for c in e.string.ascii_uppercase]
    assert all(len(t)==1 for t in letters)
    e.letters=torch.tensor([t[0] for t in letters],device=device)
    cfg=e.Qwen2_5OmniConfig.from_pretrained(e.MODEL,local_files_only=True).thinker_config
    model,info=e.Thinker.from_pretrained(e.MODEL,config=cfg,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
    assert not info['missing_keys'] and not info['mismatched_keys']
    e.model=model.to(device).eval()
    e.model.lm_head.register_forward_pre_hook(e.final_position)
    print('loaded',device,flush=True)
def forward(row,mode,media,reads,begin):
    t=e.sync()
    a,v=media.get('audio'),media.get('video')
    if a is not None:a=np.frombuffer(a,dtype='<i2').astype('float32')/32768
    if v is not None:v=np.frombuffer(v,dtype=np.uint8).reshape(-1,168,224,3).copy()
    batch,tail=e.build(e.p,row,mode,(a,v),None)
    batch={k:e.update(x) for k,x in batch.items()}
    pre=(e.sync()-t)*1000
    result=e.shared(batch,tail,row['items'])
    result.update(wall_ms=(e.sync()-begin)*1000,processor_ms=pre,reads=reads)
    return result
def timed(row,mode,buf):
    begin=e.sync()
    records=[]
    for key in (['audio','video'] if mode=='av' else [mode]):
        if key not in buf:
            raw,stat=read(row,key)
            records.append(stat)
            buf[key]=raw
    return forward(row,mode,buf,records,begin)
def risk(scores):
    return sum(1-max(q['p']) for q in scores['rows'])
def experiment(rows,mode):
    start=e.sync()
    scores={};pool={};updates={}
    for r in rows:
        i=r['id']
        buf={}
        scores[i]=timed(r,mode,buf)
        if mode!='av':pool[i]=buf
        print('first',mode,i,round(scores[i]['wall_ms']),flush=True)
    if mode!='av':
        # Fixed pilot rule, rank by total uncertainty; no target field used.
        chosen=sorted(rows,key=lambda r:(-risk(scores[r['id']]),r['id']))[:len(rows)//4]
        for r in chosen:
            i=r['id']
            updates[i]=timed(r,'av',pool[i])
            assert [t['track'] for t in updates[i]['reads']]==(['a'] if mode=='video' else ['v'])
            print('add',mode,i,round(updates[i]['wall_ms']),flush=True)
    return dict(mode=mode,first=scores,updates=updates,wall_ms=(e.sync()-start)*1000,
                host=socket.gethostname(),device=e.dev,gpu=torch.cuda.get_device_name() if e.dev=='cuda' else None,
                run=os.environ.get('AWLT_RUN_DIR'),batch=hashlib.sha256(Path("batch.json").read_bytes()).hexdigest())
def ready(k):
    return all((S/(r['id']+'.json')).exists() for r in ROWS[32*k:32*k+32])
def pending(k):
    return not all((R/f'{k}-{m}.json').exists() for m in ('audio','video','av'))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--first',type=int,default=0)
    parser.add_argument('--last',type=int,default=8)
    opt=parser.parse_args()
    if opt.verify:
        count=0
        for row in ROWS:
            if not (S/(row['id']+'.json')).is_file():continue
            for mode in ('audio','video'):
                raw,rec=read(row,mode)
                print('verified',row['id'],rec,flush=True)
            count+=1
            if count>=4:break
        assert count
        return
    blocks=range(opt.first,opt.last)
    assert any(ready(k) and pending(k) for k in blocks)
    init('cpu' if opt.cpu else 'cuda')
    with torch.inference_mode():
        # Same dummy warmup for each job; do not open a study clip before its own pass.
        dummy=ROWS[0]
        forward(dummy,'av',{'audio':bytes(32000*4),'video':bytes(168*224*3*4)},[],e.sync())
        for k in blocks:
            if not ready(k) or not pending(k):continue
            rows=ROWS[32*k:32*k+32]
            modes=['audio','video','av']
            for m in modes[k%3:]+modes[:k%3]:
                path=R/f'{k}-{m}.json'
                if path.exists():continue
                print('begin',k,m,flush=True)
                result=experiment(rows,m)
                e.put(path,result)
                print('done',k,m,round(result['wall_ms']),flush=True)
if __name__=='__main__':main()
