import { timingSafeEqual } from 'node:crypto';
import { env } from 'cloudflare:workers';
import { baseline } from './contract';
import { unetProposals } from './unet-proposals';
import { finalProjectArchitecture, finalProjectTrialArchitecture } from './final-project';
export function db(){if(!env.DB)throw new Error('Database unavailable');return env.DB;}
function canonical(v:unknown):string {if(Array.isArray(v))return '['+v.map(canonical).join(',')+']';if(v&&typeof v==='object')return '{'+Object.entries(v).sort(([a],[b])=>a.localeCompare(b)).map(([k,v])=>JSON.stringify(k)+':'+canonical(v)).join(',')+'}';return JSON.stringify(v);}
export async function hash(v:unknown){const b=v instanceof ArrayBuffer?v:new TextEncoder().encode(canonical(v));return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b))).map(x=>x.toString(16).padStart(2,'0')).join('');}
export async function seed(){
 const d=db(), now=new Date().toISOString();
 const entries=await Promise.all([baseline,...unetProposals,finalProjectArchitecture,finalProjectTrialArchitecture].map(async a=>
  d.prepare('INSERT OR IGNORE INTO architectures (id,hash,payload,created_at) VALUES (?,?,?,?)')
   .bind(a.id,await hash(a),JSON.stringify(a),now)));
 await d.batch([...entries,d.prepare("INSERT OR IGNORE INTO settings (key,value) VALUES ('current',?)").bind(baseline.id)]);
}
export const requiresWriteToken = () => env.MANGA_LAB_PUBLIC === '1';

export function mutationGuard(request: Request) {
 const origin = request.headers.get('origin');
 if (origin && origin !== new URL(request.url).origin) {
  return Response.json({error: 'Cross-origin writes are not allowed'}, {status: 403});
 }
 if (!requiresWriteToken()) return null;

 const token = env.MANGA_LAB_WRITE_TOKEN;
 const authorization = request.headers.get('authorization');
 if (token && authorization) {
  const encoder = new TextEncoder();
  const actual = encoder.encode(authorization);
  const expected = encoder.encode('Bearer ' + token);
  if (actual.length === expected.length && timingSafeEqual(actual, expected)) {
   return null;
  }
 }
 return Response.json({error: 'A valid dashboard write token is required.'}, {status: 401});
}
