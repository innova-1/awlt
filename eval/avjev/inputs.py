import json, string, time
from pathlib import Path
import numpy as np
import torch
from transformers import Qwen2_5OmniProcessor

MODEL="/ssd/common/LLMs/Qwen2.5-Omni-7B"
ROWS=json.loads(Path("batch.json").read_text())
MODES=["text","audio","video","av","swap_audio","swap_video"]
def read_media(row):
    src=Path("features")
    vid=row['id']
    meta=json.loads((src/(vid+".json")).read_text())
    assert meta["sha256"]==row["sha256"]
    n=meta['seconds']
    video=np.fromfile(src/(vid+".rgb"),dtype=np.uint8).reshape(n,168,224,3)
    audio=np.fromfile(src/(vid+".pcm"),dtype='<i2').astype('float32')/32768
    assert len(audio)==n*16000 and np.std(audio)>0 and np.std(video)>0
    # Keep identical observation windows in all six arms, including the donor.
    peer=json.loads((src/(partner(row)['id']+".json")).read_text())
    keep=min(n,peer["seconds"])
    return audio[:16000*keep],video[:keep]

def processor():
    return Qwen2_5OmniProcessor.from_pretrained(MODEL,local_files_only=True)

def build(p,row,mode,media,donor):
    a,v=media
    if mode=='swap_audio': a=donor[0]
    if mode=='swap_video': v=donor[1]
    both=mode in ['av','swap_audio','swap_video']
    opts={}
    token=[]
    if mode=='audio':
        token=[{"type":"audio","audio":"clip"}]
    if mode=='video' or both:
        token=[{"type":"video","video":"clip"}]
        opts.update(videos=[v],fps=1.0)
    if mode=='audio' or both:
        opts['audio']=[a]
    if both:
        assert len(a)==len(v)*16000
    token.append({'type':'text','text':'\nChoose the best answer to the question below. Reply with only its letter.\n'})
    system="You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
    chat=[{'role':'system','content':[{'type':'text','text':system}]},{'role':'user','content':token}]
    pre=p.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
    tail='<|im_end|>\n<|im_start|>assistant\n'
    assert pre.endswith(tail),repr(pre[-85:])
    text=pre[:-len(tail)]
    batch=dict(p(text=[text],return_tensors='pt',use_audio_in_video=both,**opts))
    batch['use_audio_in_video']=both
    suffix=[]
    for item in row['items']:
        q=item['q']+'\n'+'\n'.join(f'{c}. {ans}' for c,ans in zip(string.ascii_uppercase,item['choices']))+tail
        ids=p.tokenizer.encode(q,add_special_tokens=False)
        assert p.tokenizer.encode(text+q,add_special_tokens=False)==p.tokenizer.encode(text,add_special_tokens=False)+ids
        suffix.append(ids)
    return batch,suffix

def partner(row):
    return ROWS[row['index'] ^ 1]

if __name__=="__main__":
    p=processor()
    r=ROWS[0]
    for mode in MODES:
        b,t=build(p,r,mode,read_media(r),read_media(partner(r)))
        print(mode,{k:list(v.shape) if hasattr(v,'shape') else v for k,v in b.items()},len(t))
    for row in ROWS:
        assert len(read_media(row)[0])==len(read_media(partner(row))[0])
        build(p,row,"text",(None,None),None)
    print("OK",len(ROWS))
