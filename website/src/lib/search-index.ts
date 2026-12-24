import { getAllPages, type Locale } from './navigation';
import { source } from './source';

export interface SearchIndexEntry {
  title: string;
  description: string;
  url: string;
  group: string;
  content: string;
}

/**
 * Strips HTML/JSX tags and Markdown syntax markers while preserving underscores,
 * hyphens, colons, and slashes inside technical identifiers such as `HF_ENDPOINT`,
 * `RODEL_INFERENCE_MODELS`, `Q4_0`, and `reasoning_content`.
 */
function sanitizeForSearch(markdown: string): string {
  return markdown
    .replace(/<[^>]*>/g, ' ')
    .replace(/```[\w-]*/g, ' ')
    .replace(/[`#*~>]/g, ' ')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/(^|\s)_+|_+(\s|$)/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export async function buildSearchIndex(locale: Locale): Promise<SearchIndexEntry[]> {
  const navOrder = getAllPages(locale);
  const groupByUrl = new Map(navOrder.map((item) => [item.url, item.group]));
  const indexByUrl = new Map(navOrder.map((item, i) => [item.url, i]));
  const fallbackGroup = locale === 'zh' ? '使用文档' : 'Documentation';

  const pages = await Promise.all(
    source.getPages(locale).map(async (page) => {
      const normalized = page.url.replace(/\/+$/, '');
      const processed = await page.data.getText('processed');
      return {
        title: page.data.title,
        description: page.data.description ?? '',
        url: `${normalized}/`,
        group: groupByUrl.get(normalized) ?? fallbackGroup,
        order: indexByUrl.get(normalized) ?? 999,
        content: sanitizeForSearch(processed),
      };
    }),
  );

  pages.sort((a, b) => a.order - b.order);

  return pages.map(({ order: _order, ...rest }) => rest);
}
