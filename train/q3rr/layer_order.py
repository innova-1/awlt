"""Check whether a recurrent cell needs earlier updates to exploit different frozen layers."""
from pathlib import Path
import distill as d
import math, torch, json
from torch import nn
import torch.nn.functional as F

def run():
    assert (d.O.parent/'same-run/DONE').read_text()=='18'
    d.O=Path("layer_order")
    d.O.mkdir(exist_ok=True)
    pieces=[d.load(d.D/f'g{i:03d}.pt') for i in range(int((d.D/'DONE').read_text()))]
    order=sum([p['ids'] for p in pieces],[])
    assert sorted(order)==d.ids
    ix=[order.index(i) for i in d.ids]
    h=torch.cat([p['h'] for p in pieces])[ix]
    w=d.load(d.D/'label.pt')
    anchor=d.load(Path("same-run/matched_teacher.pt"))
    d.anchor=anchor["frozen"]; d.y=anchor["dual"]
    def zprob(z):return (z@w.T).masked_fill(~d.mask,-1e9).softmax(-1)
    assert torch.allclose(zprob(h),d.anchor,atol=1e-5)
    def norm(t):return F.layer_norm(t,(t.shape[-1],))
    sources=[norm(torch.cat([p['inner'][str(k)] for p in pieces])[ix]) for k in [12,24,36]]+[norm(h)]
    scale=h.square().mean().sqrt()
    for seed in [500,501,502]:
        for setting in ['ordered','mean','parallel']:
            torch.manual_seed(seed)
            cell=nn.Sequential(nn.Linear(h.shape[-1],128),nn.SiLU(),nn.Linear(128,h.shape[-1],bias=False))
            nn.init.zeros_(cell[-1].weight)
            mean=torch.stack(sources).mean(0)
            views=[mean]*4 if setting=='mean' else sources
            def model(rows,seq,propagate=True):
                base=h[rows]
                z=base
                for features in seq:
                    state=z if propagate else base
                    z=z+scale*cell((norm(state)+features[rows])/math.sqrt(2))
                return z
            opt=torch.optim.AdamW(cell.parameters(),lr=3e-4,weight_decay=.01)
            tr=d.idx['train']
            chunks=tr[torch.randperm(len(tr))].split(16)
            for k,rows in enumerate(chunks):
                opt.param_groups[0]['lr']=3e-4*min(1,(k+1)/2)*(.5+.5*math.cos(math.pi*k/len(chunks)))
                out=model(rows,views,setting!='parallel')
                loss=d.student_loss(out@w.T,rows)
                assert loss.isfinite()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(cell.parameters(),1.);opt.step()
            with torch.no_grad():
                rows=torch.arange(len(d.ids))
                final=zprob(model(rows,views,setting!='parallel'))
                against=zprob(model(rows,views,False))
                reverse=zprob(model(rows,list(reversed(views)),setting!='parallel'))
                ps=dict(trained=final,no_feedback=against,reversed=reverse)
                test=d.idx["test"]
                print('test flips vs trained',setting,seed,{key:int((p[test].argmax(1)!=final[test].argmax(1)).sum()) for key,p in ps.items()})
                d.publish(f'{setting}-{seed}',ps)
    (d.O/'DONE').write_text('9')
if __name__=='__main__':run()
