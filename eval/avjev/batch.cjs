const fs=require('node:fs'),crypto=require('node:crypto');
const rows=require('./manifest.json');
const reserved=new Set([...rows.map(r=>r.id),...require('./test_balance.json').map(r=>r.video_id)]);
const train=require('./train_balance.json');
const other=Object.groupBy(train.filter(q=>!q.question_deleted&&q.anser&&!reserved.has(q.video_id)),q=>q.question_content.trim());
const byID=Object.groupBy(train.filter(q=>!q.question_deleted&&q.anser),q=>q.video_id);
const excluded={};
for(const r of rows){
    const data=fs.readFileSync('media/'+r.id+'.mp4');
    if(!data.subarray(4,8).equals(Buffer.from("ftyp"))) throw Error(r.id);
    r.sha256=crypto.createHash('sha256').update(data).digest('hex');
    r.size=data.length;
    r.items.forEach((q,i)=>{
       const donor=byID[r.id][i].unmatch_audio;
       // This batch uses only the original clip's track. Keep the query for timing only.
       if(donor) excluded[q.uid]={reason:'requires alternate track',donor};
       const template=byID[r.id][i].question_content.trim();
       const freqs=Object.groupBy(other[template],x=>x.anser.replaceAll('_',' '));
       const majority=Object.keys(freqs).sort((a,b)=>freqs[b].length-freqs[a].length||a.localeCompare(b))[0];
       q.prior=q.choices.indexOf(majority);
       if(q.prior<0)throw Error(majority);
    })
}
fs.writeFileSync("batch.json",JSON.stringify(rows,null,2));
fs.writeFileSync("excluded.json",JSON.stringify(excluded,null,2));
const qs=rows.flatMap(r=>r.items).filter(q=>!excluded[q.uid]);
for(const [name,items] of Object.entries({all:qs,...Object.groupBy(qs,q=>q.kind)}))
 console.log(name,items.length,items.filter(q=>q.prior===q.gold).length,items.reduce((s,q)=>s+1/q.choices.length,0)/items.length);
