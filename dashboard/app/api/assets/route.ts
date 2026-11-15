import { env } from 'cloudflare:workers';
import { db, hash, mutationGuard, requiresWriteToken } from '@/lib/server';

// Keep each row below D1's BLOB limits while supporting the existing 10 MB upload limit.
const partSize = 1024 * 1024;

export async function GET(request: Request) {
 const key = new URL(request.url).searchParams.get('key');
 if (!key || !/^[a-f0-9]{64}$/.test(key)) return new Response('Invalid asset', {status: 400});

 const headers = {
  'X-Content-Type-Options': 'nosniff',
  'Cache-Control': 'private, max-age=86400',
 };
 if (requiresWriteToken()) {
  // D1 serializes BLOB results as arrays of byte values.
  const {results} = await db().prepare(
   'SELECT mime, bytes FROM worker_assets WHERE key = ? ORDER BY part',
  ).bind(key).all<{mime: string; bytes: number[]}>();
  if (!results.length) return new Response('Not found', {status: 404});
  return new Response(new Blob(results.map(row => Uint8Array.from(row.bytes))), {
   headers: {...headers, 'Content-Type': results[0].mime},
  });
 }

 const object = await env.BUCKET?.get(key);
 if (!object) return new Response('Not found', {status: 404});
 return new Response(object.body, {
  headers: {...headers, 'Content-Type': object.httpMetadata?.contentType || 'application/octet-stream'},
 });
}

export async function POST(request: Request) {
 const denied = mutationGuard(request);
 if (denied) return denied;

 const data = await request.arrayBuffer();
 if (data.byteLength > 10_000_000) return Response.json({error: 'Images must be under 10 MB'}, {status: 413});
 const bytes = new Uint8Array(data);
 const mime = bytes[0] === 137 && bytes[1] === 80 && bytes[2] === 78 && bytes[3] === 71 ? 'image/png'
  : bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255 ? 'image/jpeg'
  : String.fromCharCode(...bytes.slice(0, 4)) === 'RIFF' && String.fromCharCode(...bytes.slice(8, 12)) === 'WEBP' ? 'image/webp'
  : null;
 if (!mime) return Response.json({error: 'Upload PNG, JPEG or WebP images'}, {status: 400});
 const key = await hash(data);

 if (requiresWriteToken()) {
  const database = db();
  const parts: D1PreparedStatement[] = [];
  for (let offset = 0; offset < data.byteLength; offset += partSize) {
   parts.push(database.prepare('INSERT OR IGNORE INTO worker_assets VALUES (?, ?, ?, ?)').bind(
    key, offset / partSize, mime, data.slice(offset, offset + partSize),
   ));
  }
  await database.batch(parts);
 } else {
  if (!env.BUCKET) return Response.json({error: 'Asset storage unavailable'}, {status: 503});
  await env.BUCKET.put(key, data, {httpMetadata: {contentType: mime}});
 }
 return Response.json({url: '/api/assets?key=' + key, sha256: key});
}
