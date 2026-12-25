// Run in avjev/p0 with v2 train/test JSON and the original batch.json in the parent.
const fs=require('node:fs'),hash=s=>require('node:crypto').createHash('sha256').update(s).digest('hex')
const tr=require('../train_balance.json'), test=require('../test_balance.json'), old=require('../batch.json')
const hold=new Set([...test.map(x=>x.video_id),...old.map(x=>x.id)])
const valid=tr.filter(x=>!x.question_deleted && x.anser)
const vocab=Object.groupBy(valid,x=>x.question_content.trim())
const groups=Object.groupBy(valid.filter(x=>/^\d{8}$/.test(x.video_id)&&!hold.has(x.video_id)&&!x.unmatch_audio),x=>x.video_id)
const clips=[]
for(const id of Object.keys(groups).sort((a,b)=>hash('avjev-p0-v1'+a).localeCompare(hash('avjev-p0-v1'+b)))){
  const g=groups[id]
  if(g.length<5||g.length>8||new Set(g.map(x=>JSON.parse(x.type)[0])).size!==3)continue
  const items=g.map((r,j)=>{
    const t=r.question_content.trim(), vals=Array.isArray(r.templ_values)?r.templ_values.slice():JSON.parse(r.templ_values.trim()||'[]')
    const q=t.replace(/<[^>]+>/g,()=>vals.shift()).replaceAll('_',' ')
    const answers=[...new Set(vocab[t].map(x=>x.anser))].sort((a,b)=>hash(id+j+a).localeCompare(hash(id+j+b)))
    if(vals.length||q.includes('undefined')||q.includes('<')||answers.length<2||answers.length>26||!answers.includes(r.anser))return null
    return {uid:id+'-'+j,kind:JSON.parse(r.type)[0],q,choices:answers.map(a=>a.replaceAll('_',' ')),gold:answers.indexOf(r.anser)}
  })
  if(items.includes(null)||new Set(items.map(x=>x.q.toLowerCase().replace(/[?？]/g,'').trim())).size!==items.length)continue
  clips.push({id,index:clips.length,items})
}
console.log('eligible',clips.length)
if(clips.length<256)throw Error("Insufficient")
const batch=clips.slice(0,256)
fs.writeFileSync('batch.json',JSON.stringify(batch))
fs.writeFileSync('prior_hashes.json',JSON.stringify(old.map(r=>r.sha256)))
const q=batch.flatMap(r=>r.items)
console.log(batch.length,q.length,Object.entries(Object.groupBy(q,i=>i.kind)).map(([k,v])=>[k,v.length]),hash(fs.readFileSync('batch.json')))
console.log(batch.slice(0,4).map(x=>x.id))
