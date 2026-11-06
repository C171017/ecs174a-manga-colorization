# Manga Lab · ECS 174A

Private ChatGPT Site for immutable experiment history and interactive 3D architecture inspection.

- App: `components/Lab.tsx`, canvas renderer `components/ArchitectureScene.tsx`.
- Validated shared data contract: `lib/contract.ts`. Server routes: `app/api/`.
- Hosted storage: D1 `DB` and R2 `BUCKET`, provisioned by Sites. Migrations in `drizzle/`.
- Integration: `docs/INTEGRATION.md`, `scripts/import_experiment.py`.
- Current baseline: proposed three-convolution spatially preserving grayscale-to-RGB model. No real runs or dataset inventory yet.
- Do not weaken private Site access: shared records and service imports rely on the owner-private Sites boundary. Audience changes require a separate authorization review of API routes.

Run `npm run dev` for preview. Local migrations must be applied to `.wrangler/state` using the generated build's Wrangler config. Hosted and local data are separate. `npx tsc --noEmit` checks types. `python3 scripts/verify_api.py` checks local API invariants (local QA records only).

The UI uses perspective-projected 3D tensor blocks. Their dimensions and compressed channel depth are schematic; tensor labels are authoritative. Edges support skips and topological automatic layout; supplied positions support custom encoder/decoder layouts. No literal input-image textures or generated result data are used.
