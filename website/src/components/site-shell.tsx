'use client';

import Image from 'next/image';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import {
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronRight,
  Languages,
  Link2,
  Menu,
  Moon,
  Search,
  Sun,
  X,
} from 'lucide-react';
import {
  getNavigation,
  localized,
  toOppositeLocalePath,
  type Locale,
} from '@/lib/navigation';
import { issuesUrl, llmsTxtPath, releasesUrl, repoUrl } from '@/lib/shared';

interface SearchEntry {
  title: string;
  description: string;
  url: string;
  group: string;
  content: string;
}

export interface TocItem {
  title: ReactNode;
  url: string;
  depth: number;
}

function BrandMark() {
  return (
    <Image
      src="/icon.png"
      width={34}
      height={34}
      alt=""
      aria-hidden="true"
      className="brand-icon"
    />
  );
}

export function Header() {
  const path = usePathname();
  const zh = path === '/zh' || path.startsWith('/zh/');
  const locale: Locale = zh ? 'zh' : 'en';
  const t = (en: string, cn: string) => (zh ? cn : en);
  const url = useCallback((href: string) => localized(href, locale), [locale]);

  const [menu, setMenu] = useState(false);
  const [dark, setDark] = useState(false);
  const [query, setQuery] = useState('');
  const [entries, setEntries] = useState<SearchEntry[]>([]);
  const [status, setStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const dialog = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const loadedLocale = useRef<Locale | null>(null);

  const loadSearchIndex = useCallback(async () => {
    if (loadedLocale.current === locale) return;
    setStatus('loading');
    try {
      const response = await fetch(url('/search-index.json'));
      if (!response.ok) throw new Error('Search index unavailable');
      const data: SearchEntry[] = await response.json();
      setEntries(data);
      loadedLocale.current = locale;
      setStatus('ready');
    } catch {
      setStatus('error');
    }
  }, [locale, url]);

  const openSearch = useCallback(async () => {
    if (!dialog.current?.open) dialog.current?.showModal();
    input.current?.focus();
    await loadSearchIndex();
  }, [loadSearchIndex]);

  useEffect(() => {
    void loadSearchIndex();
  }, [loadSearchIndex]);

  useEffect(() => {
    setDark(document.documentElement.dataset.theme === 'dark');
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        void openSearch();
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [openSearch]);

  useEffect(() => {
    setMenu(false);
    if (dialog.current?.open) dialog.current.close();
    setQuery('');
  }, [path]);

  function toggleTheme() {
    const nextDark = document.documentElement.dataset.theme !== 'dark';
    setDark(nextDark);
    document.documentElement.dataset.theme = nextDark ? 'dark' : 'light';
    try {
      localStorage.setItem('rin-docs-theme', nextDark ? 'dark' : 'light');
    } catch {
      // Ignore storage failures in restricted contexts.
    }
  }

  const terms = query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
  const results = entries
    .map((entry) => {
      const titleLower = entry.title.toLocaleLowerCase();
      const descLower = entry.description.toLocaleLowerCase();
      const contentLower = entry.content.toLocaleLowerCase();
      const haystack = `${titleLower} ${descLower} ${contentLower}`;
      const score = terms.reduce(
        (acc, term) =>
          acc +
          (titleLower.includes(term) ? 10 : 0) +
          (descLower.includes(term) ? 4 : 0) +
          (contentLower.includes(term) ? 1 : 0),
        0,
      );
      return {
        ...entry,
        score,
        matches: terms.every((term) => haystack.includes(term)),
      };
    })
    .filter((entry) => !terms.length || entry.matches)
    .sort((a, b) => b.score - a.score)
    .slice(0, terms.length ? 20 : 8);

  const normalizedPath = path.replace(/\/+$/, '') || '/';
  const homeUrl = url('/');
  const isHome = normalizedPath === homeUrl;
  const isCli = normalizedPath.includes('/docs/reference/cli');
  const isHttp = normalizedPath.includes('/docs/reference/http-api');
  const isDocs = normalizedPath.includes('/docs') && !isCli && !isHttp;
  const languageUrl = toOppositeLocalePath(path, locale);

  return (
    <>
      <header className="site-header">
        <div className="header-inner">
          <Link
            href={homeUrl}
            className="brand"
            aria-label={t('Rodel.Inference home', 'Rodel.Inference 首页')}
          >
            <BrandMark />
            <span>
              Rodel.Inference
              <span className="brand-sub">LOCAL AI OPERATING LAYER · .NET</span>
            </span>
          </Link>
          <nav
            className="desktop-nav"
            aria-label={t('Main navigation', '主导航')}
          >
            <Link className={isHome ? 'active' : ''} href={homeUrl}>
              {t('Overview', '概览')}
            </Link>
            <Link className={isDocs ? 'active' : ''} href={url('/docs')}>
              {t('Documentation', '文档')}
            </Link>
            <Link className={isCli ? 'active' : ''} href={url('/docs/reference/cli')}>
              {t('CLI', 'CLI 参考')}
            </Link>
            <Link className={isHttp ? 'active' : ''} href={url('/docs/reference/http-api')}>
              {t('HTTP API', 'HTTP API')}
            </Link>
          </nav>
          <div className="header-actions">
            <button
              type="button"
              className="search-trigger"
              onClick={() => void openSearch()}
              aria-label={t('Search documentation', '搜索文档')}
            >
              <Search size={15} />
              <span>{t('Search docs', '搜索文档')}</span>
              <kbd>Ctrl K</kbd>
            </button>
            <Link
              href={languageUrl}
              className="language-switch"
              aria-label={zh ? 'Switch to English' : '切换到简体中文'}
            >
              <Languages size={15} />
              <span>{zh ? 'EN' : '中文'}</span>
            </Link>
            <button
              type="button"
              className="icon-button"
              onClick={toggleTheme}
              aria-label={
                dark
                  ? t('Switch to light theme', '切换浅色主题')
                  : t('Switch to dark theme', '切换深色主题')
              }
            >
              {dark ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            <a
              className="github-link"
              href={repoUrl}
              target="_blank"
              rel="noreferrer"
            >
              <span>GitHub</span>
              <ArrowUpRight size={14} />
            </a>
            <button
              type="button"
              className="icon-button mobile-menu"
              onClick={() => setMenu((open) => !open)}
              aria-expanded={menu}
              aria-label={t('Toggle navigation menu', '展开或收起导航菜单')}
            >
              {menu ? <X size={19} /> : <Menu size={19} />}
            </button>
          </div>
        </div>
        {menu ? (
          <nav
            className="mobile-navigation"
            aria-label={t('Mobile navigation', '移动端导航')}
          >
            <Link href={homeUrl}>{t('Overview', '概览')}</Link>
            <Link href={languageUrl}>{zh ? 'English' : '简体中文'}</Link>
            <a href={releasesUrl} target="_blank" rel="noreferrer">
              {t('GitHub Releases ↗', 'GitHub Releases ↗')}
            </a>
            {getNavigation(locale).map((group) => (
              <div key={group.number}>
                <strong>
                  {group.number} · {group.title}
                </strong>
                {group.items.map((item) => (
                  <Link href={item.url} key={item.url}>
                    {item.title}
                  </Link>
                ))}
              </div>
            ))}
          </nav>
        ) : null}
      </header>

      <dialog
        ref={dialog}
        className="search-dialog"
        aria-label={t('Search documentation', '搜索文档')}
        onClick={(event) => {
          if (event.target === dialog.current) dialog.current?.close();
        }}
      >
        <div className="search-dialog-header">
          <Search size={17} />
          <input
            ref={input}
            type="text"
            role="searchbox"
            autoComplete="off"
            spellCheck={false}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Escape') {
                event.preventDefault();
                dialog.current?.close();
              }
            }}
            placeholder={t(
              'Search commands, APIs, errors, or concepts…',
              '搜索命令、API、错误或概念……',
            )}
          />
          <kbd>Esc</kbd>
        </div>
        <div className="search-results">
          {status === 'loading' ? (
            <p className="search-caption">{t('Loading index…', '正在加载索引……')}</p>
          ) : status === 'error' ? (
            <p className="search-caption">
              {t('Search index could not be loaded.', '无法加载静态搜索索引。')}
            </p>
          ) : results.length === 0 ? (
            <div className="no-results">
              <BookOpen size={24} />
              <p>{t('No matching documentation found.', '未找到匹配的文档。')}</p>
              <small>
                {t(
                  'Try keywords like rin serve, ModelScope, IChatClient, CUDA, or profile.',
                  '可以试试 rin serve、ModelScope、IChatClient、显存或配置档等关键词。',
                )}
              </small>
            </div>
          ) : (
            <>
              <div className="search-caption">
                {terms.length
                  ? t(
                      `${results.length} matching page(s)`,
                      `找到 ${results.length} 篇相关文档`,
                    )
                  : t('Recommended starting pages', '推荐入门文档')}
              </div>
              {results.map((entry) => (
                <Link
                  key={entry.url}
                  href={entry.url}
                  className="search-result"
                  onClick={() => dialog.current?.close()}
                >
                  <BookOpen size={16} />
                  <span>
                    <strong>{entry.title}</strong>
                    <small>
                      {entry.group}
                      {entry.description ? ` · ${entry.description}` : ''}
                    </small>
                  </span>
                  <ChevronRight size={15} />
                </Link>
              ))}
            </>
          )}
        </div>
        <div className="search-dialog-footer">
          <span>
            {t(
              'Client-side static index · no external search queries',
              '客户端静态索引 · 搜索不向外部发送请求',
            )}
          </span>
          <span>
            <kbd>Esc</kbd> {t('or click backdrop to close', '或点击遮罩关闭')}
          </span>
        </div>
      </dialog>
    </>
  );
}

export function Footer({ locale }: { locale: Locale }) {
  const zh = locale === 'zh';
  const t = (en: string, cn: string) => (zh ? cn : en);
  const url = (href: string) => localized(href, locale);

  return (
    <footer className="site-footer">
      <div className="footer-top">
        <div className="footer-brand">
          <BrandMark />
          <strong>Rodel.Inference</strong>
          <span>{t('Local models. Native workers. One .NET API.', '本地模型，原生 Worker，统一 .NET API。')}</span>
        </div>
        <nav aria-label={t('Footer links', '页脚链接')}>
          <Link href={url('/docs/guide/install')}>{t('Install', '安装')}</Link>
          <Link href={url('/docs/reference/cli')}>{t('CLI', 'CLI 参考')}</Link>
          <Link href={url('/docs/reference/http-api')}>{t('HTTP API', 'HTTP API')}</Link>
          <Link href={url('/docs/reference/faq')}>{t('FAQ', '常见问题')}</Link>
          <a href={releasesUrl} target="_blank" rel="noreferrer">
            {t('Releases', '发行版')}
            <ArrowUpRight size={13} />
          </a>
          <a href={repoUrl} target="_blank" rel="noreferrer">
            GitHub
            <ArrowUpRight size={13} />
          </a>
        </nav>
      </div>
      <div className="footer-bottom">
        <span>
          {t(
            'MIT License · Built for .NET 10 & NativeAOT · Primary validation target: Windows x64.',
            'MIT 许可证 · 面向 .NET 10 与 NativeAOT · 主要验证目标：Windows x64。',
          )}
        </span>
        <span>
          <a href={llmsTxtPath}>llms.txt</a> · <a href={issuesUrl} target="_blank" rel="noreferrer">{t('Report an issue', '提交反馈')}</a>
        </span>
      </div>
    </footer>
  );
}

export function CopyLink({ locale }: { locale: Locale }) {
  const [copied, setCopied] = useState(false);
  const zh = locale === 'zh';

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable.
    }
  }

  return (
    <button type="button" className="copy-link" onClick={handleCopy}>
      {copied ? <Check size={13} /> : <Link2 size={13} />}
      <span>{copied ? (zh ? '已复制链接' : 'Link copied') : (zh ? '复制本页链接' : 'Copy link')}</span>
    </button>
  );
}

export function Contents({ items, locale }: { items: TocItem[]; locale: Locale }) {
  const [active, setActive] = useState<string>('');
  const zh = locale === 'zh';

  useEffect(() => {
    const ids = items
      .map((item) => item.url.replace(/^#/, ''))
      .filter(Boolean);
    if (!ids.length) return;

    const elements = ids
      .map((id) => document.getElementById(id))
      .filter((el): el is HTMLElement => el !== null);
    if (!elements.length) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible[0]?.target.id) {
          setActive(`#${visible[0].target.id}`);
        }
      },
      { rootMargin: '-96px 0px -65% 0px', threshold: 0 },
    );

    for (const el of elements) observer.observe(el);
    return () => observer.disconnect();
  }, [items]);

  return (
    <aside className="toc" aria-label={zh ? '本页目录' : 'On this page'}>
      <div className="eyebrow">{zh ? '本页目录' : 'ON THIS PAGE'}</div>
      {items.length > 0 ? (
        <nav>
          {items.map((item) => (
            <a
              key={item.url}
              href={item.url}
              className={[
                active === item.url ? 'active' : '',
                item.depth > 2 ? 'toc-nested' : '',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              {item.title}
            </a>
          ))}
        </nav>
      ) : (
        <p className="toc-empty">{zh ? '本页无二级标题' : 'No subsections'}</p>
      )}
      <div className="toc-help">
        <div className="eyebrow">{zh ? '需要帮助？' : 'NEED HELP?'}</div>
        <strong>{zh ? '运行诊断或反馈问题' : 'Diagnostics & feedback'}</strong>
        <p>
          {zh
            ? '先运行 rin doctor 检查硬件、后端与注册表可达性，必要时附脱敏日志提交 Issue。'
            : 'Run rin doctor to check hardware, payloads, and registry reachability before filing an issue.'}
        </p>
        <a href={issuesUrl} target="_blank" rel="noreferrer">
          {zh ? '前往 GitHub Issues' : 'Open GitHub Issues'}
          <ArrowUpRight size={13} />
        </a>
      </div>
    </aside>
  );
}
