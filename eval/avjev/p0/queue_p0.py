"""Poll available lab nodes. Use at most two idle cards, never block a card on downloads."""
import time, socket, json, fcntl, hashlib, subprocess as sp, sys, random, shutil
from pathlib import Path
from acquire import ready,pending
ROOT=Path('/ssd/yanjc/experiments')
PY='/ssd/yanjc/anaconda3/envs/awlt/bin/python'
version=hashlib.sha256(b''.join(Path(f).read_bytes() for f in ['acquire.py','inputs.py','evaluate.py','batch.json'])).hexdigest()[:12]
def find_gpu():
    query=lambda *cmd:sp.check_output(['nvidia-smi',*cmd,'--format=csv,noheader,nounits'],text=True,timeout=12).strip()
    for s in query('--query-gpu=index,name,memory.free,utilization.gpu').splitlines():
        i,name,n,u=s.split(', ')
        if int(n)<23050 or int(u)>0 or not ('4090' in name or 'A800' in name):continue
        if not query('-i',i,'--query-compute-apps=pid'):return i
def poll():
    with open('schedule.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if Path('STOP').exists():return True
        todo=[i for i in range(8) if pending(i)]
        if not todo:return True
        logs=[json.loads(f.read_text()) for f in (ROOT/'runs').glob('*-avp0-work-*/run.json')]
        active=[r for r in logs if r['state'] in ('运行中','启动中','待核查')]
        if len(active)>=2 or any(r['host']==socket.gethostname() for r in active): return False
        def covers(r,k):
            a,b=map(int,r['name'].split('-')[-2:])
            return a<=k<b
        def ok(i):
            errors=[r for r in logs if covers(r,i) and r['state'] in ('失败','启动失败')]
            return len(errors)<6 and sum('GPU busy' not in Path(r['log']).read_text(errors='replace')[-1400:] for r in errors if Path(r['log']).exists())<2
        available=[i for i in todo if ready(i) and not any(covers(r,i) for r in active) and ok(i)]
        if not available:return False
        gpu=find_gpu()
        if gpu is None:return False
        left=min(available);right=left+1
        while right in available and right-left<3:right+=1
        print('dispatch',left,right,gpu,version,flush=True)
        sp.run([sys.executable,str(ROOT/'exp.py'),'start','--gpu',gpu,'--name',f'avp0-work-{left}-{right}',
         '--cwd',str(Path.cwd()),'--version',version,'--title',f'P0 先听与先看、按需补读及全开 B{left}至{right-1}',
         '--result','results','--','env','HF_HUB_OFFLINE=1','TOKENIZERS_PARALLELISM=false','OMP_NUM_THREADS=3',
         PY,'-Bu','acquire.py','--first',str(left),'--last',str(right)],check=True)
    return False
if __name__=='__main__':
    assert shutil.which('ffmpeg') and Path(PY).exists()
    for k in range(900):
        try:
            if poll():break
        except (ValueError,OSError,sp.SubprocessError) as e:print("transient",repr(e),flush=True)
        if k%15==0: print('poll',k,flush=True)
        time.sleep(random.uniform(32,52))
    else:print('queue time limit')
