// Node >=22. Use the v2 training split only. Test serves only as a video ID exclusion list.
const fs=require("node:fs"), crypto=require("node:crypto");
const sha=s=>crypto.createHash('sha256').update(s).digest('hex');
const train=require("./train_balance.json"), excluded=new Set(require("./test_balance.json").map(r=>r.video_id));
const valid=train.filter(r=>!r.question_deleted && r.anser);
const vocab=Object.groupBy(valid,x=>x.question_content.trim());
const groups=Object.groupBy(valid.filter(x=>/^\d{8}$/.test(x.video_id)&&!excluded.has(x.video_id)),x=>x.video_id);
const ids=Object.keys(groups).filter(i=>groups[i].length>=5 && new Set(groups[i].map(r=>JSON.parse(r.type)[0])).size===3)
.sort((a,b)=>Number(groups[b].length>=8)-Number(groups[a].length>=8)||sha("jev1"+a).localeCompare(sha("jev1"+b))).slice(0,32);
let manifest=ids.map((id,index)=>({id,index,items:groups[id].map((r,j)=>{
    let vals=(Array.isArray(r.templ_values)?r.templ_values.slice():JSON.parse(r.templ_values.trim()||"[]")), t=r.question_content.trim(), q=t.replace(/<[^>]+>/g,()=>vals.shift()).replaceAll('_',' ');
    let choices=[...new Set(vocab[t].map(v=>v.anser))].sort((a,b)=>sha(id+j+a).localeCompare(sha(id+j+b)));
    if(vals.length||q.includes("undefined")||choices.length>26||choices.length<2||!choices.includes(r.anser))throw Error(t);
    return {uid:id+"-"+j,source:r.question_id,kind:JSON.parse(r.type)[0],q,choices:choices.map(v=>v.replaceAll('_',' ')),gold:choices.indexOf(r.anser)};
})}));
fs.writeFileSync("manifest.json",JSON.stringify(manifest,null,2));
console.log(ids.length,manifest.reduce((n,g)=>n+g.items.length,0),ids.slice(0,6),['train','test'].map(k=>sha(fs.readFileSync(k+'_balance.json'))));
