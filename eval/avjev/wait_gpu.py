"""One finite GPU queue across shared nodes for the E4 eight-question pilot."""
import fcntl, hashlib, json, random, subprocess as sp, sys, time, os
from pathlib import Path

ROOT=Path('/ssd/yanjc/experiments')
job='avjev-e4-'+Path.cwd().name
revision=hashlib.sha256(Path('inputs.py').read_bytes()+Path('evaluate.py').read_bytes()).hexdigest()[:12]
def smi(*args):
    return sp.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True,timeout=12).strip()

def queue():
    with open('e4.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if Path('STOP_GPU').exists(): return True
        logs=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*-'+job+'-*/run.json')]
        if any(x['state'] in ['启动中','运行中','完成','待核查'] for x in logs):return True
        if len(logs)>=2:return True
        for x in logs:
            log=Path(x['log']).read_text(errors='replace')[-2000:]
            if not ('GPU busy' in log or 'GPU changed' in log):return True
        for line in smi('--query-gpu=index,name,memory.free,utilization.gpu').splitlines():
            i,name,free,util=line.split(', ')
            if not ('4090' in name or 'A800' in name) or int(free)<23100 or int(util):continue
            if smi('-i',i,'--query-compute-apps=pid'):continue
            cmd=[sys.executable,str(ROOT/'exp.py'),'start','--gpu',i,'--name',job,
                 '--version',revision,'--cwd',str(Path.cwd()),'--title','E4 共享声画前缀与独立读出 1/4/8 问',
                 '--result','results/cuda','--','env','HF_HUB_OFFLINE=1','OMP_NUM_THREADS=3',
                 'TOKENIZERS_PARALLELISM=false','/ssd/yanjc/anaconda3/envs/awlt/bin/python',
                 '-Bu','evaluate.py','--device','cuda','--limit','3','--bench','3']
            return sp.run(cmd).returncode==0
    return False

if __name__=='__main__':
    deadline=time.monotonic()+4*3600
    while time.monotonic()<deadline:
        try:
            if queue():break
        except (OSError,sp.SubprocessError,ValueError) as exc:
            print('transient',repr(exc),flush=True)
        time.sleep(random.uniform(50,85))
    else:print("No available card in four hours; queue closed.")
