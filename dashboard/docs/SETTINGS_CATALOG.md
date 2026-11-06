# Settings catalog

The `/settings` page imports all 100 entries from the JSON companion to **Manga colorization: adjustable settings catalog**, `C171017/ecs174a-final-project` commit `7d25bc208047bf0ae503dabffa55c3ffc5ef328b` (November 5, 2026).

- Source data: `lib/project-settings.json`, preserved without changes.
- Download copies: `public/settings/manga-settings-catalog.json` and `public/settings/catalog.md`.
- UI: `components/SettingsCatalog.tsx`; route: `app/settings/page.tsx`.
- Entry: **Settings catalog** in the dashboard header, available independently of experiment loading.

The default view highlights 12 essential settings; all 100 are available in seven expandable categories. Search matches stable keys, categories, defaults, constraints, status and explanations. Category and status filters combine with search. Documented plans, proposed defaults, future extensions, verified source values, and required unset values retain their source status.

This page is a reference catalog, not an executable training configuration or training control panel. It does not mutate saved architectures, run configurations, data, or cloud resources.

For updates, replace both JSON copies and the Markdown download from the same reviewed source revision; update the pinned source URL and provenance in the UI and this document. Verify 100 unique keys and identical source/download data, run TypeScript/build checks, and exercise search, filters, category expansion, downloads and dashboard navigation in a browser.
