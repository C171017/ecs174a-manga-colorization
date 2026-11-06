# Settings catalog

The `/settings` page imports all 100 entries from the JSON companion to **Manga colorization: adjustable settings catalog**, `C171017/ecs174a-final-project` commit `7d25bc208047bf0ae503dabffa55c3ffc5ef328b` (November 5, 2026).

- Source data: `lib/project-settings.json`, preserved without changes.
- Download copies: `public/settings/manga-settings-catalog.json` and `public/settings/catalog.md`.
- UI: `components/SettingsCatalog.tsx`; route: `app/settings/page.tsx`.
- Entry: **Settings catalog** in the dashboard header, available independently of experiment loading.

The default view presents seven illustrated, color-coded categories. Selecting a category opens its settings; View all shows the complete catalog. Search matches stable keys, categories, defaults, constraints, status and explanations. Status filtering combines with search. Detailed constraints, stable keys, types and status provenance are available under each setting’s Details disclosure. All 100 original settings and their source values are preserved. The page has no full-width brand header; navigation, source links and downloads are kept compact.

Category illustrations are generated with the built-in ImageGen tool, saved as transparent WebP assets under `public/settings/illustrations/`. Final prompts and asset mapping are in `docs/settings-illustrations.json`. Color is accompanied by category names and explanatory image text; it is never the only category signal.

Each of the 100 individual settings also has a purpose-specific, accessible inline SVG concept diagram. `components/SettingVisual.tsx` combines explicit per-key mappings from `components/setting-visuals/`, whose drawings use the shared primitives and inherit the section color. These diagrams illustrate concepts, not measured results; setting values remain separate text, with the original reference JSON unchanged.

All 100 settings have a separate approximate importance rating in `lib/setting-priorities.json`, accessed through `lib/setting-priorities.ts`. Within each selected category and across View all/search results, cards are sorted by descending score and divided into Essential (90–100), High priority (70–89), Tune when needed (40–69), and Optional/later (0–39). The score describes review priority for the first reproducible tiny-CNN RGB baseline; it is a judgment, not a measurement, tuning benefit or universal ranking. Each card exposes its rationale in Details. Conditional notes are visible on the cards, including required budget/lifecycle review before paid cloud runs regardless of the general score. Equal scores use stable setting-key order. The source catalog JSON and downloads remain unchanged.

This page is a reference catalog, not an executable training configuration or training control panel. It does not mutate saved architectures, run configurations, data, or cloud resources.

For updates, replace both JSON copies and the Markdown download from the same reviewed source revision; update the pinned source URL and provenance in the UI and this document. Verify 100 unique keys and identical source/download data, run TypeScript/build checks, and exercise search, filters, category navigation, Details disclosures, downloads and dashboard navigation in a browser.
