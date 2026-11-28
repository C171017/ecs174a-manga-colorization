import {z} from 'zod';
import {db, mutationGuard} from '@/lib/server';
import type {Run} from '@/lib/contract';
import {reviewSelection, reviewVersion, qualitySummary} from '@/lib/visual-quality';

const grade = z.number().int().min(0).max(25);
const row = z.object({sampleId: z.string(), color: grade, coverage: grade, boundaries: grade, ink: grade}).strict();
const requestSchema = z.object({snapshot: z.string().max(100), version: z.literal(reviewVersion),
  lease: z.string().uuid(), ratings: z.array(row).min(1).max(6).optional()}).strict();

export async function POST(request: Request) {
  const denied = mutationGuard(request);
  if (denied) return denied;
  const parsed = requestSchema.safeParse(await request.json().catch(() => null));
  if (!parsed.success) return Response.json({error: 'Invalid review payload'}, {status: 400});
  const {snapshot, version, lease, ratings} = parsed.data;
  const database = db();
  const payload = await database.prepare('SELECT payload FROM runs WHERE id=?').bind(snapshot).first<string>('payload');
  if (!payload) return Response.json({error: 'Unknown snapshot'}, {status: 404});
  const run: Run = JSON.parse(payload);
  const {samples, benchmark} = reviewSelection(run);
  if (run.status !== 'completed' || !samples.length) return Response.json({error: 'No eligible validation predictions'}, {status: 409});
  const key = 'visual:' + version + ':' + snapshot;
  if (!ratings) {
    const claim = JSON.stringify({lease, expires: Date.now() + 12 * 60000});
    const result = await database.prepare(`INSERT INTO settings(key,value) VALUES (?,?)
      ON CONFLICT(key) DO UPDATE SET value=excluded.value WHERE json_extract(settings.value,'$.expires') <= ?`)
      .bind(key, claim, Date.now()).run();
    return Response.json({claimed: result.meta.changes === 1});
  }
  if (ratings.length !== samples.length || ratings.some((r, i) => r.sampleId !== samples[i].id))
    return Response.json({error: 'Review must cover the selected validation pages in order'}, {status: 400});
  const summary = qualitySummary(ratings, benchmark);
  const record = JSON.stringify({summary, ratings, reviewedAt: new Date().toISOString()});
  const updated = await database.prepare("UPDATE settings SET value=? WHERE key=? AND json_extract(value,'$.lease')=?")
    .bind(record, key, lease).run();
  return Response.json({saved: updated.meta.changes === 1}, {status: updated.meta.changes ? 200 : 409});
}
