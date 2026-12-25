"""One frozen Qwen3-Omni pass per MMAR item; cache answer states only."""
from pathlib import Path
import torch, json, time, os, random, math
from transformers import Qwen3OmniMoeThinkerForConditionalGeneration as Thinker,Qwen3OmniMoeConfig
A=Path('/ssd/yanjc/awlt_results')
M='/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking'
D=Path('states')
def save(obj,f):
    t=f.with_suffix('.part')
    torch.save(obj,t)
    t.replace(f)
@torch.inference_mode()
def run():
    print('start',torch.__version__,torch.get_num_threads(),flush=True)
    D.mkdir(exist_ok=True)
    inp=torch.load(A/'rrsd_paper_cache.pt',map_location='cpu',weights_only=True,mmap=True)
    p=json.loads((A/'paper_p0_hf.json').read_text())
    assert set(inp)==set(p) and len(p)==1000
    cfg=Qwen3OmniMoeConfig.from_pretrained(M,local_files_only=True).thinker_config
    model,info=Thinker.from_pretrained(M,config=cfg,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
    assert not info['missing_keys'] and not info['mismatched_keys'],str(info['missing_keys'][:5])
    model.eval()
    head=model.lm_head.weight[32:38].detach().float().clone()
    save(head,D/'label.pt')
    model.lm_head=torch.nn.Identity()
    L=len(model.model.layers)
    print('loaded',L,head.shape,flush=True)
    captured={}
    def take(key):
        def hook(module,args,out):
            v=out[0] if isinstance(out,tuple) else out
            captured[key]=v[torch.arange(len(lens)),lens-1].detach().float().clone()
        return hook
    for k in [L//4,L//2,3*L//4]:
        model.model.layers[k-1].register_forward_hook(take(str(k)))
    ids=sorted(inp,key=lambda i:(len(inp[i]['input_ids']),i))
    # Interleave source IDs for progress snapshots. Length-sorted inside each minibatch.
    groups=[ids[i:i+12] for i in range(0,len(ids),12)]
    random.Random(822).shuffle(groups)
    groups=[groups[0][:2],groups[0][2:]]+groups[1:]
    start=time.time()
    for j,keys in enumerate(groups):
        f=D/f'g{j:03d}.pt'
        if f.exists():continue
        lens=torch.tensor([int(inp[i]['attention_mask'].sum()) for i in keys])
        b=len(keys); l=max(len(inp[i]['input_ids']) for i in keys)
        t=max(inp[i]['input_features'].shape[-1] for i in keys)
        data={'input_ids':torch.zeros(b,l,dtype=torch.long),'attention_mask':torch.zeros(b,l,dtype=torch.long),
              'input_features':torch.zeros(b,128,t,dtype=torch.bfloat16),'feature_attention_mask':torch.zeros(b,t,dtype=torch.int32)}
        for n,i in enumerate(keys):
            for name,u in data.items():
                v=inp[i][name]
                u[n,...,:v.shape[-1]]=v
        captured.clear()
        out=model(**data,use_cache=False,return_dict=True)
        last=out.logits[torch.arange(b),lens-1].float().clone()
        del out
        assert len(captured)==3 and last.isfinite().all()
        z=last@head.T
        assert z.isfinite().all()
        save(dict(ids=keys,h=last,inner=dict(captured),z=z),f)
        print('shard',j+1,len(groups),'seconds',round(time.time()-start,2),'tokens',int(lens.sum()),flush=True)
    (D/'DONE').write_text(str(len(groups)))
if __name__=='__main__':run()
