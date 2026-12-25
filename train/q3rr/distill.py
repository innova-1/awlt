"""RRSD on frozen Qwen3-Omni MMAR answer states. No answer labels in training."""
from pathlib import Path
import torch, json, os, sys, math, time, statistics
from torch import nn
import torch.nn.functional as F
A=Path('/ssd/yanjc/awlt_results')
D=Path('states')
matched='--same-run' in sys.argv
O=Path('same-run') if matched else Path("results")
sys.path.insert(0,'/ssd/yanjc/Data/audio/mmar/meta')
from evaluation import string_match
def read(path):return json.loads((A/path).read_text())
def load(path):return torch.load(path,map_location='cpu',weights_only=True)
T={r['id']:r for r in read('paper-chains-readout/rows.json')}
base=read('paper_p0_hf.json')
splits={k:[r['id'] for r in read('rrsd_paper_base_probs.'+k+'.json')] for k in ('test','val')}
ids=sorted(T)
reserved=set(splits['test']+splits['val'])
splits['train']=[i for i in ids if i not in reserved]
assert len(ids)==len(base)==1000 and len(splits['test'])==146 and len(splits['val'])==148
assert set(T)==set(base) and len(splits['train'])==706
for a,b in [('train','test'),('val','test'),('train','val')]:
    assert not {x.split('_',1)[0] for x in splits[a]} & {x.split('_',1)[0] for x in splits[b]}
n=torch.tensor([len(T[i]['choices']) for i in ids])
mask=torch.arange(6)[None,:]<n[:,None]
def vec(q,k):
    a=torch.tensor([float(q.get(c,0)) for c in 'ABCDEF'])
    a[k:]=0
    assert a.isfinite().all() and a.min()>=0 and a.sum()>0
    return a/a.sum()
anchor=torch.stack([vec(base[i],int(k)) for i,k in zip(ids,n)])
y=[]; strict=[]; broken=0; fallback=[]
for j,i in enumerate(ids):
    r=T[i];target=[];valid=[]
    for c in range(2):
        q=r['q_per_chain'].get(str(c))
        ok=bool(q) and not r['trunc_per_chain'][c] and r['finish_per_chain'][c]=='stop'
        valid.append(ok)
        if not ok:broken+=1
        target.append(vec(q,int(n[j])) if ok else anchor[j])
    fallback.append((2-sum(valid))/2)
    y.append((target[0]+target[1])*.5)
    strict.append(all(valid) and target[0].argmax().item()==target[1].argmax().item())
y=torch.stack(y)
idx={k:torch.tensor([ids.index(i) for i in ix]) for k,ix in splits.items()}
clean=idx['train'][torch.tensor(strict)[idx['train']]]
print('RRSD',len(ids),len(clean),broken,'fallback chains',flush=True)
# Gold is accessed by evaluation only.
def evaluate(p):
    assert p.isfinite().all()
    results={}
    for split in ['val','test']:
        pp=p[idx[split]]
        correct=torch.tensor([int(string_match(T[i]['answer'],T[i]['choices'][a],T[i]['choices'])) for i,a in zip(splits[split],pp.argmax(1).tolist())])
        confidence=pp.max(1).values
        k=round(.9*len(pp))
        results[split]=dict(acc=100*correct.float().mean().item(),n=len(pp),hits=int(correct.sum()),
              brier_top=float(((confidence-correct)**2).mean()),risk90=100*(1-float(correct[confidence.argsort(descending=True)[:k]].float().mean())))
    return results

def publish(name,preds):
    rows={key:evaluate(p) for key,p in preds.items()}
    tmp=O/(name+'.new')
    tmp.write_text(json.dumps(rows,indent=2))
    tmp.replace(O/(name+'.json'))
    torch.save({k:v.detach() for k,v in preds.items()},O/(name+'.pt'))
    print(name,[(k,r['test']['hits']) for k,r in rows.items()],flush=True)
def student_loss(logits,ix):
    # H(qbar, student) + .05 KL(p0 || student); single choice task.
    logp=F.log_softmax(logits.masked_fill(~mask[ix],-1.e9),dim=-1)
    return -(y[ix]*logp).sum(-1).mean()+.05*F.kl_div(logp,anchor[ix],reduction='batchmean')

def run():
    global anchor,y
    O.mkdir(exist_ok=True)
    publish('teachers',dict(p0=anchor,dual=y))
    if '--audit' in sys.argv:return
    for _ in range(2160):
        if (D/'DONE').exists():break
        time.sleep(30)
    if not (D/'DONE').exists():raise TimeoutError('incomplete state cache')
    count=int((D/'DONE').read_text())
    pieces=[load(D/f'g{j:03d}.pt') for j in range(count)]
    order=sum([z['ids'] for z in pieces],[])
    assert sorted(order)==ids
    ix=[order.index(i) for i in ids]
    h=torch.cat([z['h'] for z in pieces])[ix]
    internal={l:torch.cat([z['inner'][l] for z in pieces])[ix] for l in pieces[0]['inner']}
    head=load(D/'label.pt')
    def probs(z):return (z@head.T).masked_fill(~mask,-1.e9).softmax(1)
    p=probs(h)
    agree=(p.argmax(1)==anchor.argmax(1)).float().mean().item()
    print("cached p0 agreement",agree,flush=True)
    if not matched:
        assert agree>.90
    else:
        # Do not mix historical GPU p0 with this run's frozen CPU answer states.
        # Match both KL anchor and invalid-chain fallback to the same pre-update head.
        stored=torch.cat([z['z'] for z in pieces])[ix]
        assert torch.isfinite(stored).all() and torch.allclose(stored,h@head.T,rtol=1e-4,atol=1e-4)
        ref=stored.masked_fill(~mask,-1.e9).softmax(1)
        assert torch.equal(ref.argmax(1),p.argmax(1))
        old=anchor
        anchor=ref
        y=y+torch.tensor(fallback)[:,None]*(anchor-old)
        assert y.min()>-1e-6 and torch.allclose(y.sum(1),torch.ones(len(ids)),atol=2e-6)
        y=y.clamp_min(0)
        y=y/y.sum(1,keepdim=True)
        audit={'historical_agreement':agree,'n':len(ids),'same_forward_agreement':1.0}
        for tag,take in [('test',idx['test']),('val',idx['val']),('all',torch.arange(len(ids)))]:
            def compare(u,v):
                return dict(agree=int((u.argmax(1)==v.argmax(1)).sum()),n=len(u),mean_TV=float((u-v).abs().sum(1).mean()/2))
            audit[tag]=compare(p[take],old[take])
            if tag!='all':
                prev=read('rrsd_paper_base_probs.'+tag+'.json')
                historical=torch.tensor([r['probs'] for r in prev])
                audit[tag+'_old_p0_vs_old_batched']=compare(old[take],historical)
                audit[tag+'_cpu_vs_old_batched']=compare(p[take],historical)
        print('cross-run audit',audit,flush=True)
        (O/'audit.json').write_text(json.dumps(audit,indent=2))
        publish('matched_teacher',dict(frozen=anchor,dual=y))
    publish('frozen',dict(frozen=p))
    scale=h.square().mean().sqrt()
    for seed in [500,501,502]:
        for name,steps,source,consensus in [
            ('once',1,None,False),('loop',4,None,False),('loop-consensus',4,None,True),
            ('loop-l12',4,'12',False),('loop-l24',4,'24',False),('loop-l36',4,'36',False)]:
            torch.manual_seed(seed)
            cell=nn.Sequential(nn.Linear(h.shape[1],128),nn.SiLU(),nn.Linear(128,h.shape[1],bias=False))
            nn.init.zeros_(cell[-1].weight)
            def delta(z,rows):
                u=F.layer_norm(z,(z.shape[-1],))
                if source is not None:u=(u+F.layer_norm(internal[source][rows],(z.shape[-1],)))/math.sqrt(2)
                return scale*cell(u)
            optimizer=torch.optim.AdamW(cell.parameters(),lr=3e-4,weight_decay=.01)
            tr=clean if consensus else idx['train']
            chunks=tr[torch.randperm(len(tr))].split(16)
            for j,rows in enumerate(chunks):
                optimizer.param_groups[0]['lr']=3e-4*min(1,(j+1)/2)*(.5+.5*math.cos(math.pi*j/len(chunks)))
                z=h[rows]
                losses=[]
                for k in range(1,steps+1):
                    z=z+delta(z,rows)
                    if k in (1,2,4):losses.append(student_loss(z@head.T,rows))
                loss=torch.stack(losses).mean()
                assert loss.isfinite()
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(cell.parameters(),1.);optimizer.step()
            with torch.no_grad():
                rows=torch.arange(len(ids));z=h;d=delta(h,rows)
                out={}
                for k in range(1,steps+1):
                    z=z+delta(z,rows)
                    if k in (1,2,4):out[f'k{k}']=probs(z)
                if steps==4:
                    out['once_x4']=probs(h+4*d)
                    out['once_same_norm']=probs(h+d*((z-h).norm(dim=1,keepdim=True)/d.norm(dim=1,keepdim=True).clamp_min(1e-7)))
                key=f'{name}-{seed}'
                publish(key,out)
                torch.save(dict(cell=cell.state_dict(),scale=scale,source=source,seed=seed),O/(key+'.weights'))
    (O/'DONE').write_text('18')
if __name__=='__main__': run()
