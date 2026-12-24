import { docs } from 'collections/server';
import { loader } from 'fumadocs-core/source';
import { i18n } from './i18n';
import { docsContentRoute, docsRoute, siteOrigin } from './shared';
import type { Locale } from './navigation';

export const source = loader({
  baseUrl: docsRoute,
  source: docs.toFumadocsSource(),
  i18n,
});

export function getPageMarkdownUrl(page: (typeof source)['$inferPage']) {
  const segments = [...page.slugs, 'content.md'];
  const prefix = page.locale === 'zh' ? '/zh' : '';

  return {
    segments,
    url: `${prefix}${docsContentRoute}/${segments.join('/')}`,
  };
}

export async function getLLMText(page: (typeof source)['$inferPage']) {
  const processed = await page.data.getText('processed');
  return `# ${page.data.title} (${page.url})\n\n${processed}`;
}

export function buildLlmsIndex(locale: Locale = 'en'): string {
  const pages = source.getPages(locale);
  const lines = [
    '# Rodel.Inference Documentation',
    '',
    '> Local models. Native workers. One .NET API.',
    '',
    ...pages.map((page) => {
      const desc = page.data.description ? `: ${page.data.description}` : '';
      return `- [${page.data.title}](${siteOrigin}${page.url}/)${desc}`;
    }),
  ];
  return `${lines.join('\n')}\n`;
}

export async function buildLlmsFull(locale: Locale = 'en'): Promise<string> {
  const pages = source.getPages(locale);
  const sections = await Promise.all(pages.map((page) => getLLMText(page)));
  return `${sections.join('\n\n---\n\n')}\n`;
}
