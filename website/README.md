# Rodel.Inference documentation

The English-first user guide with matching Simplified Chinese pages, built with Next.js and Fumadocs.

## Development

Use Node.js 24 and npm from this directory:

```sh
npm ci
npm run dev
```

The development server prints its local URL. Content lives in `content/docs`; `name.mdx` is English
and `name.zh.mdx` is its Chinese counterpart. Keep both in the same change.

## Validation

```sh
npm audit --audit-level=low
npm run lint
npm run types:check
npm run build
```

`npm ci` uses the committed lockfile. Dependency updates must retain a clean advisory report and
pass type checking and production generation.

## Ownership

- `src/lib/source.ts` loads the MDX content.
- `src/lib/i18n.ts` defines supported languages.
- `src/lib/layout.shared.tsx` configures shared navigation.
- `src/app/[lang]/docs` serves the documentation; `src/app/api/search` serves search.
- `src/app/[lang]/og/docs` generates documentation images.
- `src/app/llms.txt`, `src/app/llms-full.txt` and the localized MDX route expose the guide as text.

User-facing changes must update both languages. Show only implemented behavior, copy console output
from real runs, and distinguish native validation from contract tests. Maintainer build instructions
belong in [docs/development.md](../docs/development.md), rather than being duplicated in user pages.

The project is MIT licensed; npm dependencies retain their own licenses. Preserve their notices
when distributing a built site. This repository does not automatically deploy the documentation.
