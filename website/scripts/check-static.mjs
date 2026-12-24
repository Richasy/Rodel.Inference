import assert from 'node:assert/strict';
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const docsDir = path.join(root, 'content', 'docs');
const out = path.join(root, 'out');
const origin = 'https://rin.richasy.net';

async function collectFiles(directory, suffix) {
  const entries = await readdir(directory, { withFileTypes: true });
  const nested = await Promise.all(
    entries.map((entry) => {
      const file = path.join(directory, entry.name);
      return entry.isDirectory()
        ? collectFiles(file, suffix)
        : file.endsWith(suffix)
          ? [file]
          : [];
    }),
  );
  return nested.flat();
}

function decodeHtml(value) {
  return value
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#(\d+);/g, (_, code) => String.fromCodePoint(Number(code)));
}

function extractTags(html, tag) {
  return [...html.matchAll(new RegExp(`<${tag}\\b[^>]*>`, 'g'))].map((match) =>
    Object.fromEntries(
      [...match[0].matchAll(/([\w:-]+)="([^"]*)"/g)].map((attr) => [
        attr[1],
        decodeHtml(attr[2]),
      ]),
    ),
  );
}

// 1. Verify English/Chinese bilingual pairing & navigation coverage
const allMdx = await collectFiles(docsDir, '.mdx');
const zhFiles = allMdx.filter((f) => f.endsWith('.zh.mdx'));
const enFiles = allMdx.filter((f) => !f.endsWith('.zh.mdx'));

const normalizeKey = (file) =>
  path
    .relative(docsDir, file)
    .replaceAll(path.sep, '/')
    .replace(/\.zh\.mdx$/, '')
    .replace(/\.mdx$/, '');

const enKeys = enFiles.map(normalizeKey).sort();
const zhKeys = zhFiles.map(normalizeKey).sort();
assert.deepEqual(enKeys, zhKeys, 'English and Chinese article sets differ');

const navSource = await readFile(path.join(root, 'src', 'lib', 'navigation.ts'), 'utf8');
const navUrls = [...navSource.matchAll(/url:\s*'(\/docs[^']*)'/g)].map((m) => m[1]);
const expectedUrls = enKeys.map((key) =>
  key === 'index' ? '/docs' : `/docs/${key}`,
);
assert.deepEqual(
  [...navUrls].sort(),
  [...expectedUrls].sort(),
  'navigation.ts does not match the exact set of content/docs MDX files',
);

// 2. Verify no empty leaf sections or duplicate top-level headings within an article
for (const file of allMdx) {
  const raw = await readFile(file, 'utf8');
  // Preserve non-empty body while ignoring Markdown headings inside fenced code blocks
  const stripped = raw.replace(/^```[\s\S]*?^```/gm, '(code)');
  const h2s = [...stripped.matchAll(/^## (.+)$/gm)].map((m) => m[1].trim());
  assert.equal(new Set(h2s).size, h2s.length, `Duplicate H2 heading in ${file}`);
  assert.ok(
    !/^(#{2,3}) [^\n]+\r?\n\s*\r?\n(#{2,3}) /m.test(stripped) ||
      [...stripped.matchAll(/^(#{2,3}) [^\n]+\r?\n\s*\r?\n(#{2,3}) /gm)].every(
        (m) => m[2].length > m[1].length,
      ),
    `Empty heading section in ${file}`,
  );
}

// 3. Verify required static artifacts exist
for (const required of [
  'index.html',
  'zh/index.html',
  '404.html',
  'robots.txt',
  'sitemap.xml',
  'search-index.json',
  'zh/search-index.json',
  'llms.txt',
  'llms-full.txt',
  'icon.png',
  'favicon.png',
]) {
  const full = path.join(out, required);
  assert.ok((await stat(full)).isFile(), `Missing exported artifact: ${required}`);
}

const enIndex = JSON.parse(await readFile(path.join(out, 'search-index.json'), 'utf8'));
const zhIndex = JSON.parse(await readFile(path.join(out, 'zh/search-index.json'), 'utf8'));
assert.equal(enIndex.length, enKeys.length, 'English search index page count mismatch');
assert.equal(zhIndex.length, zhKeys.length, 'Chinese search index page count mismatch');

// 3b. Verify technical identifiers survive search-index sanitization in both languages
for (const [label, index] of [
  ['en', enIndex],
  ['zh', zhIndex],
]) {
  for (const term of ['HF_ENDPOINT', 'RODEL_INFERENCE_MODELS', 'Q4_0', 'reasoning_content']) {
    const lower = term.toLocaleLowerCase();
    const hit = index.some((entry) =>
      `${entry.title} ${entry.description} ${entry.content}`.toLocaleLowerCase().includes(lower),
    );
    assert.ok(hit, `Search index (${label}) failed to match technical identifier: ${term}`);
  }
}

// 3c. Verify custom bilingual 404.html is exported with recovery links
const notFoundHtml = await readFile(path.join(out, '404.html'), 'utf8');
assert.ok(
  notFoundHtml.includes('页面不存在') &&
    notFoundHtml.includes('href="/docs/"') &&
    notFoundHtml.includes('href="/zh/docs/"'),
  'Exported 404.html is missing bilingual recovery content',
);

// 4. Verify every internal link, canonical trailing slash, and #anchor across all exported HTML pages
const pages = new Map();
for (const file of await collectFiles(out, '.html')) {
  const html = await readFile(file, 'utf8');
  pages.set(file, {
    ids: new Set([...html.matchAll(/\bid="([^"]*)"/g)].map((m) => decodeHtml(m[1]))),
    links: extractTags(html, 'a'),
    images: extractTags(html, 'img'),
  });
}

let checkedLinks = 0;
for (const [file, page] of pages) {
  const pagePath = `/${path.relative(out, file).replaceAll(path.sep, '/')}`;
  for (const { href } of page.links) {
    if (!href || href.startsWith('mailto:') || href.startsWith('javascript:')) continue;
    const url = new URL(href, origin + pagePath);
    if (url.origin !== origin) continue;
    let target = path.join(out, decodeURIComponent(url.pathname));
    let info;
    try {
      info = await stat(target);
    } catch {
      assert.fail(`Broken internal link ${href} in ${pagePath}`);
    }
    if (info.isDirectory()) {
      assert.ok(
        url.pathname.endsWith('/'),
        `Internal page link missing canonical trailing slash: ${href} in ${pagePath}`,
      );
      target = path.join(target, 'index.html');
      assert.ok((await stat(target)).isFile(), `Missing index.html for ${href} in ${pagePath}`);
    }
    if (url.hash && pages.has(target)) {
      const anchor = decodeURIComponent(url.hash.slice(1));
      assert.ok(
        pages.get(target).ids.has(anchor),
        `Broken anchor #${anchor} (${href}) in ${pagePath}`,
      );
    }
    checkedLinks++;
  }
  for (const img of page.images) {
    assert.ok('alt' in img, `Image missing alt attribute in ${pagePath}`);
  }
}

console.log(
  `Verified ${enKeys.length} bilingual doc pairs, ${pages.size} HTML pages, and ${checkedLinks} internal links/anchors.`,
);
