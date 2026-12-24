# Rodel.Inference documentation site

The canonical bilingual user documentation site for Rodel.Inference (<https://rin.richasy.net/>),
built with Next.js static export and Fumadocs Core + MDX. English is served at `/` and `/docs/`,
and Simplified Chinese is served at `/zh/` and `/zh/docs/`.

## Local development

Requires Node.js 24 and npm. Run from `website/`:

```powershell
npm ci
npm run dev
```

- English overview: `http://localhost:3000/`
- English guide: `http://localhost:3000/docs/`
- Chinese overview: `http://localhost:3000/zh/`
- Chinese guide: `http://localhost:3000/zh/docs/`

Search runs locally against pre-generated static indexes (`/search-index.json` and
`/zh/search-index.json`) with `Ctrl+K`. No backend search API, external fonts, analytics, or
third-party trackers are loaded.

## Validation & static packaging

```powershell
npm audit --audit-level=low
npm run lint
npm run types:check
npm run build
npm run check:static
npm run package:static
```

- `build` runs `next build` (`output: "export"`) into `out/`, followed by `postbuild`
  (`scripts/normalize-export-segments.mjs`) to normalize Windows segment paths in `out/`.
- `check:static` verifies English/Chinese `.mdx` pairing, exact alignment with
  `src/lib/navigation.ts`, heading hygiene, required static artifacts (`sitemap.xml`, `robots.txt`,
  `search-index.json`, `zh/search-index.json`, `llms.txt`, `404.html`), and every internal link and
  `#anchor` across all exported HTML pages.
- `package:static` prepares a clean `build/publish-*` directory with pre-compressed `.gz` files and
  an external SHA-256 manifest for Nginx static hosting. See [`deploy/README.md`](deploy/README.md).

## Single source of truth & ownership

- `content/docs/` — canonical user documentation (`name.mdx` English, `name.zh.mdx` Chinese).
  Keep both languages synchronized in the same PR.
- `src/lib/navigation.ts` — single source of truth for sidebar grouping, ordering, breadcrumbs,
  prev/next links, sitemap entries, and static validation.
- `src/components/` — custom site shell, interactive usage showcase, sidebar, TOC, and MDX renderers
  (`<Callout>`, `<Cards>`, `<Card>`, code copy blocks, and GitHub-style `> [!NOTE]` alerts via
  `src/lib/remark-alerts.mjs`).
- `src/app/` — static App Router trees for `(en)` and `(zh)`, offline search indexes, `sitemap.ts`,
  `robots.ts`, and `llms.txt` / `llms-full.txt` / `llms.mdx`.

Show only implemented behavior, copy console output from real runs, and keep contributor build /
test / packaging instructions in [`docs/development.md`](../docs/development.md) rather than
duplicating them across user pages.
