import { env } from 'cloudflare:workers';
import { baseline } from './contract';
import { unetProposals } from './unet-proposals';
export function db(){if(!env.DB)throw new Error('Database unavailable');return env.DB;}
function canonical(v:unknown):string {if(Array.isArray(v))return '['+v.map(canonical).join(',')+']';if(v&&typeof v==='object')return '{'+Object.entries(v).sort(([a],[b])=>a.localeCompare(b)).map(([k,v])=>JSON.stringify(k)+':'+canonical(v)).join(',')+'}';return JSON.stringify(v);}
export async function hash(v:unknown){const b=v instanceof ArrayBuffer?v:new TextEncoder().encode(canonical(v));return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b))).map(x=>x.toString(16).padStart(2,'0')).join('');}
export async function seed(){
 const d=db(), now=new Date().toISOString();
 const entries=await Promise.all([baseline,...unetProposals].map(async a=>
  d.prepare('INSERT OR IGNORE INTO architectures (id,hash,payload,created_at) VALUES (?,?,?,?)')
   .bind(a.id,await hash(a),JSON.stringify(a),now)));
 await d.batch([...entries,d.prepare("INSERT OR IGNORE INTO settings (key,value) VALUES ('current',?)").bind(baseline.id)]);
}
export function mutationGuard(r:Request){const origin=r.headers.get('origin');if(origin&&origin!==new URL(r.url).origin)return Response.json({error:'Cross-origin writes are not allowed'},{status:403});return null;}
