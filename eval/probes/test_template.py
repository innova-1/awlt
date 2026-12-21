import sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'eval'))
from mmar_data import load_mmar
from gen_mmar_qwen3omni import load_wav_16k
from vllm import LLM, SamplingParams
AUD='<|audio_start|><|audio_pad|><|audio_end|>'

def main():
    samples=[s for s in load_mmar('/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json','/ssd/yanjc/Data/audio/mmar/extract') if len(s.choices)==4][:2]
    def body(s):
        opts="\n".join(f"({L}) {c}" for L,c in zip("ABCD",s.choices))
        return f"State: {AUD}\nQuestion: {s.question}\nOptions:\n{opts}\n"
    llm=LLM(model='/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking', tensor_parallel_size=2, dtype='bfloat16',
            max_model_len=4096, gpu_memory_utilization=0.5, limit_mm_per_prompt={'audio':1}, max_num_seqs=8,
            disable_custom_all_reduce=True)
    sp=SamplingParams(max_tokens=256, temperature=1.0, top_p=0.95, top_k=20)
    reqs=[]
    for s in samples:
        b=body(s)
        reqs.append({'prompt': b+'The correct answer is (', 'multi_modal_data':{'audio':load_wav_16k(s.audio)}, 'tag':'plain+prefix'})
        reqs.append({'prompt': b, 'multi_modal_data':{'audio':load_wav_16k(s.audio)}, 'tag':'plain'})
        reqs.append({'prompt': f'<|im_start|>user\n{b}<|im_end|>\n<|im_start|>assistant\n', 'multi_modal_data':{'audio':load_wav_16k(s.audio)}, 'tag':'chat'})
    outs=llm.generate([{k:v for k,v in r.items() if k!='tag'} for r in reqs], sp)
    for r,o in zip(reqs,outs):
        print('===', r['tag'], '===')
        print(repr(o.outputs[0].text[:500]))


if __name__ == '__main__':
    main()
