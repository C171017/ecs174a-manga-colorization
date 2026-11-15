# Manga Lab · ECS 174A

Public dashboard for immutable experiment history and interactive 3D architecture inspection. Anyone can browse at https://ecs174.c171017.com. Imports and image uploads require a write token.

- App: `components/Lab.tsx`, canvas renderer `components/ArchitectureScene.tsx`.
- Validated shared data contract: `lib/contract.ts`. Server routes: `app/api/`.
- Cloudflare Workers stores experiment records and image bytes in the `ecs174-manga-lab` D1 database. The legacy ChatGPT Site uses its own D1 and R2 bindings.
- Integration: `docs/INTEGRATION.md`, `scripts/import_experiment.py`.
- Current baseline: proposed three-convolution spatially preserving grayscale-to-RGB model. No real runs or dataset inventory yet.

Run `npm run dev` for preview. Local migrations must be applied to `.wrangler/state` using the generated build's Wrangler config. Hosted and local data are separate. `npx tsc --noEmit` checks types. `python3 scripts/verify_api.py` checks local API invariants (local QA records only).

The UI uses perspective-projected 3D tensor blocks. Their dimensions and compressed channel depth are schematic; tensor labels are authoritative. Edges support skips and topological automatic layout; supplied positions support custom encoder/decoder layouts. No literal input-image textures or generated result data are used.

## Cloudflare Workers deployment

Workers Builds watches `main` in `C171017/ecs174a-manga-colorization`, with `dashboard` as the root directory. Its build command is `npm run build:workers && npx tsc --noEmit --incremental false`, followed by `npm run deploy:workers`. Preview builds are disabled. Normal local builds and the legacy Site use their existing configuration.

For a new D1 database, apply `drizzle/0000_past_hedge_knight.sql` and `drizzle/0001_worker_assets.sql` before connecting it to the Worker. Deployments reuse the production database. Store the write token as the Cloudflare Worker runtime secret `MANGA_LAB_WRITE_TOKEN`; the experiment-import workflow reads the separate GitHub Actions secret `MANGA_LAB_WORKER_TOKEN`. Set both to the same value when rotating the token. Never add the value to source or build variables.
