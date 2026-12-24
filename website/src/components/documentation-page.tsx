import Link from 'next/link';
import {
  ArrowLeft,
  ArrowRight,
  ChevronRight,
  Clock3,
  ExternalLink,
  FileText,
} from 'lucide-react';
import { notFound } from 'next/navigation';
import { getPageMarkdownUrl, source } from '@/lib/source';
import { getAllPages, localized, type Locale } from '@/lib/navigation';
import { gitConfig, issuesUrl } from '@/lib/shared';
import { Contents, CopyLink } from './site-shell';
import { getMDXComponents } from './mdx';

export async function DocumentationPage({
  slug,
  locale,
}: {
  slug?: string[];
  locale: Locale;
}) {
  const zh = locale === 'zh';
  const pages = getAllPages(locale);
  const page = source.getPage(slug, locale);
  if (!page) notFound();

  const MDX = page.data.body;
  const pageUrl = page.url.replace(/\/+$/, '');
  const index = pages.findIndex((item) => item.url === pageUrl);
  const entry = index >= 0 ? pages[index] : undefined;
  const previous = index > 0 ? pages[index - 1] : undefined;
  const next = index >= 0 && index < pages.length - 1 ? pages[index + 1] : undefined;

  const text = await page.data.getText('processed');
  const minutes = Math.max(
    1,
    Math.ceil(zh ? text.length / 400 : text.split(/\s+/).filter(Boolean).length / 210),
  );
  const markdownUrl = getPageMarkdownUrl(page).url;
  const editUrl = `https://github.com/${gitConfig.user}/${gitConfig.repo}/blob/${gitConfig.branch}/website/content/docs/${page.path}`;

  return (
    <>
      <main id="main-content" className="doc-main">
        <div className="breadcrumb">
          <Link href={localized('/docs', locale)}>
            {zh ? '使用文档' : 'User guide'}
          </Link>
          {entry ? (
            <>
              <ChevronRight size={12} />
              <span>{entry.group}</span>
            </>
          ) : null}
        </div>
        <div className="article-meta">
          <span className="eyebrow">RODEL.INFERENCE / DOCUMENTATION</span>
          <span>
            <Clock3 size={13} />
            {zh ? `约 ${minutes} 分钟阅读` : `${minutes} min read`}
          </span>
        </div>
        <h1>{page.data.title}</h1>
        {page.data.description ? (
          <p className="doc-description">{page.data.description}</p>
        ) : null}
        <div className="article-tools">
          <span>
            {zh
              ? '.NET 10 · NativeAOT · Windows x64 优先验证'
              : '.NET 10 · NativeAOT · Windows x64 primary'}
          </span>
          <div className="article-actions">
            <CopyLink locale={locale} />
            <a href={markdownUrl} className="article-tool-link">
              <FileText size={13} />
              <span>Markdown</span>
            </a>
            <a
              href={editUrl}
              className="article-tool-link"
              target="_blank"
              rel="noreferrer"
            >
              <ExternalLink size={13} />
              <span>{zh ? '编辑此页' : 'Edit'}</span>
            </a>
          </div>
        </div>
        <article className="prose">
          <MDX components={getMDXComponents()} />
        </article>
        <div className="article-end">
          <span>{zh ? '继续阅读' : 'Continue reading'}</span>
          <span className="tiny-blocks">▪ ▪ ▪</span>
        </div>
        <nav
          className="page-navigation"
          aria-label={zh ? '相邻文档' : 'Adjacent guides'}
        >
          {previous ? (
            <Link href={previous.url}>
              <small>
                <ArrowLeft size={13} />
                {zh ? '上一篇' : 'Previous'}
              </small>
              <strong>{previous.title}</strong>
            </Link>
          ) : (
            <div />
          )}
          {next ? (
            <Link href={next.url}>
              <small>
                {zh ? '下一篇' : 'Next'}
                <ArrowRight size={13} />
              </small>
              <strong>{next.title}</strong>
            </Link>
          ) : (
            <Link href={localized('/docs', locale)}>
              <small>
                {zh ? '回到导读' : 'Back to overview'}
                <ArrowRight size={13} />
              </small>
              <strong>{zh ? '文档导读' : 'Overview'}</strong>
            </Link>
          )}
        </nav>
        <p className="doc-feedback">
          {zh ? '发现描述与实际行为不一致？' : 'Spot a gap or mismatch with observed behavior? '}
          <a href={issuesUrl} target="_blank" rel="noreferrer">
            {zh ? '在 GitHub Issues 反馈 ↗' : 'File an issue on GitHub ↗'}
          </a>
        </p>
      </main>
      <Contents items={page.data.toc} locale={locale} />
    </>
  );
}
