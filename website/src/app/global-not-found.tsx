import type { Metadata } from 'next';
import Link from 'next/link';
import { ArrowLeft, BookOpen } from 'lucide-react';
import '@/app/global.css';

export const metadata: Metadata = {
  title: '404 · Rodel.Inference Docs',
  description: 'Page not found · 页面不存在',
};

const themeScript =
  "try{var t=localStorage.getItem('rin-docs-theme');if(!t&&window.matchMedia&&window.matchMedia('(prefers-color-scheme:dark)').matches)t='dark';document.documentElement.dataset.theme=t||'light';}catch{}";

export default function GlobalNotFound() {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <link rel="icon" href="/favicon.png" />
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>
        <main id="main-content" className="content-width not-found-page">
          <div className="eyebrow">404 / NOT FOUND</div>
          <h1>Page not found · 页面不存在</h1>
          <p>
            The documentation page you requested does not exist or may have moved.
            <br />
            你访问的文档页面不存在或已迁移。
          </p>
          <div className="hero-buttons">
            <Link className="button primary" href="/docs/">
              <BookOpen size={16} />
              English Docs
            </Link>
            <Link className="button secondary" href="/zh/docs/">
              <BookOpen size={16} />
              中文文档
            </Link>
            <Link className="text-link" href="/">
              <ArrowLeft size={14} />
              Home / 首页
            </Link>
          </div>
        </main>
      </body>
    </html>
  );
}
