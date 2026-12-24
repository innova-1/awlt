"""Qwen2.5-Omni direct finite-choice readout, one shared KV prefix per clip/mode."""
import argparse, os, hashlib, socket, time
from inputs import *
from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
from transformers import Qwen2_5OmniConfig

def sync():
    if dev=='cuda': torch.cuda.synchronize()
    return time.perf_counter()

def update(x):
    if torch.is_tensor(x):
        return x.to(dev,dtype=torch.bfloat16 if torch.is_floating_point(x) else x.dtype)
    return x

def score(z,items):
    out=[]
    for i,q in enumerate(items):
        v=z[i,letters[:len(q['choices'])]].float().softmax(0).cpu()
        assert torch.isfinite(v).all()
        out.append(dict(uid=q['uid'],kind=q['kind'],p=v.tolist(),pred=int(v.argmax()),gold=q['gold']))
    return out

def final_position(module,args):
    h=args[0]
    if endpoints is None: return (h[:,-1:,:],)
    return (h[torch.arange(h.shape[0],device=h.device),endpoints][:,None,:],)

def shared(batch,suffix,items):
    global endpoints
    endpoints=None
    start=sync()
    o=model(**batch,use_cache=True,return_dict=True)
    prefix=sync()
    cache=o.past_key_values
    n=cache.get_seq_length()
    assert n==batch["input_ids"].shape[1]
    b=len(items)
    pos0=int(model.rope_deltas.reshape(-1)[0].item())+n
    # Each independent question sees only the common prefix and its own causal tokens.
    for layer in cache.layers:
        layer.keys=layer.keys.expand(b,-1,-1,-1)
        layer.values=layer.values.expand(b,-1,-1,-1)
    size=max(map(len,suffix))
    ids=torch.tensor([s+[p.tokenizer.pad_token_id]*(size-len(s)) for s in suffix],device=dev)
    endpoints=torch.tensor([len(s)-1 for s in suffix],device=dev)
    pos=(pos0+torch.arange(size,device=dev))[None,None,:].expand(3,b,-1)
    # Right padding occurs strictly after the scored token, so a causal mask suffices.
    r=model(input_ids=ids,position_ids=pos,past_key_values=cache,use_cache=True,
            cache_position=torch.arange(n,n+size,device=dev),return_dict=True)
    endpoints=None
    result=score(r.logits[:,0],items)
    end=sync()
    return dict(prefix_tokens=n,prefix_ms=(prefix-start)*1000,suffix_ms=(end-prefix)*1000,
                total_ms=(end-start)*1000,rows=result)

def independent(batch,suffix,items):
    start=sync()
    preds=[]
    for ids,q in zip(suffix,items):
        b=batch.copy()
        b['input_ids']=torch.cat([b['input_ids'],torch.tensor([ids],device=dev)],1)
        b['attention_mask']=torch.ones_like(b['input_ids'])
        y=model(**b,use_cache=False,return_dict=True)
        preds.extend(score(y.logits[:,0],[q]))
    return dict(total_ms=(sync()-start)*1000,rows=preds)

def check(a,b):
    assert len(a)==len(b) and all(x['uid']==y['uid'] for x,y in zip(a,b))
    return dict(flips=sum(x['pred']!=y['pred'] for x,y in zip(a,b)),
                max_dp=max(abs(v-w) for x,y in zip(a,b) for v,w in zip(x['p'],y['p'])))

def put(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)

def calculate(row,mode,bench=False):
    start=sync()
    donor=partner(row)
    media=read_media(row)
    batch,suffix=build(p,row,mode,media,read_media(donor) if mode.startswith('swap') else None)
    batch={k:update(v) for k,v in batch.items()}
    pre_ms=(sync()-start)*1000
    items=row['items']
    result=shared(batch,suffix,items)
    result.update(mode=mode,id=row["id"],pre_ms=pre_ms,device=dev,host=socket.gethostname(),
                  donor=donor["id"] if mode.startswith("swap") else None,run=os.environ.get('AWLT_RUN_DIR'))
    if bench:
        base=independent(batch,suffix,items)
        diff=check(base['rows'],result['rows'])
        print('single vs shared',mode,row['id'],diff,flush=True)
        result.update(single=base,diff=diff)
        for k in [1,4,8]:
            if k<=len(items):
                record=shared(batch,suffix[:k],items[:k])
                result['k'+str(k)]=record
                result['k'+str(k)+'_diff']=check(record['rows'],result['rows'][:k])
    return result

@torch.inference_mode()
def run():
    global model,p,letters,dev,endpoints
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",choices=["cpu","cuda"],required=True)
    ap.add_argument("--limit",type=int,default=len(ROWS))
    ap.add_argument("--bench",type=int,default=1)
    opt=ap.parse_args()
    dev=opt.device
    print('device',dev,'threads',torch.get_num_threads(),flush=True)
    if dev=='cuda':
        assert torch.cuda.device_count()==1
        print(torch.cuda.get_device_name())
    out=Path("results")/dev
    out.mkdir(parents=True,exist_ok=True)
    p=processor()
    tokens=[p.tokenizer.encode(c,add_special_tokens=False) for c in string.ascii_uppercase]
    assert all(len(t)==1 for t in tokens)
    letters=torch.tensor([t[0] for t in tokens],device=dev)
    cfg=Qwen2_5OmniConfig.from_pretrained(MODEL,local_files_only=True).thinker_config
    model,info=Thinker.from_pretrained(MODEL,config=cfg,local_files_only=True,
                  dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
    assert not info['missing_keys'] and not info['mismatched_keys'],str(info['missing_keys'][:6])
    model=model.to(dev).eval()
    model.lm_head.register_forward_pre_hook(final_position)
    print("loaded",sum(w.numel() for w in model.parameters()),flush=True)
    for row in ROWS[:opt.limit]:
        for mode in MODES:
            path=out/(row['id']+'-'+mode+'.json')
            if path.exists():
                continue
            bench=(row['index']<opt.bench and mode in ['av','text'])
            r=calculate(row,mode,bench)
            assert len(r['rows'])==len(row['items'])
            put(path,r)
            print('saved',path,r['prefix_tokens'],round(r['total_ms']),flush=True)
    print('complete',opt.limit,flush=True)

if __name__=="__main__":
    run()
