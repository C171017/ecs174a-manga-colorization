import {db,seed,requiresWriteToken} from '@/lib/server';
import {reviewVersion} from '@/lib/visual-quality';
export async function GET(){try {await seed();const d=db();const [a,r,s]=await d.batch([d.prepare('SELECT * FROM architectures ORDER BY created_at'),d.prepare('SELECT * FROM runs ORDER BY created_at'),d.prepare('SELECT * FROM settings')]);const unpack=(x:any)=>({...JSON.parse(x.payload),_hash:x.hash,_savedAt:x.created_at});const settings=Object.fromEntries(s.results.map((x:any)=>[x.key,x.value]));return Response.json({architectures:a.results.map(unpack),runs:r.results.map(x=>{
 const run=unpack(x), review=settings['visual:'+reviewVersion+':'+run.id];
 if(review){const {summary}=JSON.parse(review);if(summary)run._quality=summary;}
 return run;
}),currentVersionId:settings.current,lastImportAt:settings.lastImportAt||null,writeAuthRequired:requiresWriteToken(),checkedAt:new Date().toISOString(),updateMode:'Saved training snapshots · collector imports completed sessions'},{headers:{'Cache-Control':'no-store'}});}catch{return Response.json({error:'Could not load saved experiments. Please retry.'},{status:503});}}
