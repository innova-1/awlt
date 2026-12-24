"""E1. Decode each entire clip once, verifying both streams and transfer digest."""
import hashlib, json, subprocess as sp, time
from pathlib import Path

def call(*args):
    return sp.check_output(args, timeout=135)

def decode(row):
    vid=row['id']
    f=Path('media')/(vid+'.mp4')
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    if digest!=row['sha256']:
        raise ValueError('transfer incomplete '+vid)
    info=json.loads(call('ffprobe','-v','error','-show_streams','-of','json',str(f)))
    streams={s['codec_type']:s for s in info['streams']}
    da,dv=[float(streams[k]['duration']) for k in ['audio','video']]
    assert 1 < dv < 130 and abs(da-dv)<1,(da,dv)
    args=['ffmpeg','-v','error','-xerror','-threads','2','-i',str(f),'-filter_threads','1']
    # Uniform one frame/second, letterboxed. Include only complete seconds (even frame count).
    n=int(min(da,dv)+0.03)//2*2
    assert n>=2
    v=call(*args,'-an','-vf','fps=1,scale=224:168:force_original_aspect_ratio=decrease,pad=224:168:(ow-iw)/2:(oh-ih)/2','-pix_fmt','rgb24','-frames:v',str(n),'-f','rawvideo','-')
    a=call(*args,'-vn','-ac','1','-ar','16000','-f','s16le','-')
    n=min(n,(len(a)//32000)//2*2,(len(v)//(224*168*3))//2*2)
    assert n>=2 and min(da,dv)-n<2.5 and any(a)
    d=Path("features")
    (d/(vid+'.rgb')).write_bytes(v[:n*224*168*3])
    (d/(vid+'.pcm')).write_bytes(a[:n*32000])
    record=dict(id=vid,sha256=digest,seconds=n,audio_seconds=da,video_seconds=dv,
                questions=len(row["items"]),start=[streams[k].get("start_time") for k in ("audio","video")])
    tmp=d/(vid+'.part')
    tmp.write_text(json.dumps(record))
    tmp.replace(d/(vid+'.json'))
    print('decoded',record,flush=True)

if __name__=='__main__':
    Path('features').mkdir(exist_ok=True)
    rows=json.loads(Path('batch.json').read_text())
    assert len(set(r['sha256'] for r in rows))==len(rows)
    assert len(set(q['uid'] for r in rows for q in r['items']))==sum(len(r['items']) for r in rows)
    for r in rows:
        assert {q['kind'] for q in r['items']}=={'Audio','Visual','Audio-Visual'}
        assert all(0<=q['gold']<len(q['choices'])<=26 and len(set(q['choices']))==len(q['choices']) for q in r['items'])
    todo={r['id']:r for r in rows}
    for _ in range(90):
        for vid,row in list(todo.items()):
            f=Path("media")/(vid+'.mp4')
            if not f.exists() or f.stat().st_size!=row['size']:
                continue
            decode(row)
            del todo[vid]
        if not todo:
            break
        print("waiting",len(todo),list(todo)[:5],flush=True)
        time.sleep(12)
    if todo:
        raise RuntimeError(list(todo))
    print("verified",len(rows),sum(len(r['items']) for r in rows))
