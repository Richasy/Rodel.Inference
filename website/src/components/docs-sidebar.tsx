'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { ArrowLeft, ArrowUpRight } from 'lucide-react';
import { getNavigation, localized, type Locale } from '@/lib/navigation';
import { issuesUrl } from '@/lib/shared';

export function DocsSidebar({ locale }: { locale: Locale }) {
  const path = usePathname().replace(/\/+$/, '') || '/';
  const zh = locale === 'zh';

  return (
    <aside className="docs-sidebar">
      <Link href={localized('/', locale)} className="back-home">
        <ArrowLeft size={14} />
        {zh ? '返回首页' : 'Back to overview'}
      </Link>
      <div className="sidebar-heading">
        <span className="eyebrow">RODEL.INFERENCE / DOCS</span>
        <strong>{zh ? '使用文档' : 'User guide'}</strong>
      </div>
      <nav aria-label={zh ? '文档目录' : 'Documentation navigation'}>
        {getNavigation(locale).map((group) => (
          <div className="sidebar-group" key={group.number}>
            <h2>
              <span>{group.number}</span>
              {group.title}
            </h2>
            {group.items.map((item) => (
              <Link
                href={item.url}
                key={item.url}
                aria-current={path === item.url ? 'page' : undefined}
              >
                {item.title}
              </Link>
            ))}
          </div>
        ))}
      </nav>
      <a
        className="sidebar-feedback"
        href={issuesUrl}
        target="_blank"
        rel="noreferrer"
      >
        {zh ? '提交问题与反馈' : 'Feedback & issues'}
        <ArrowUpRight size={14} />
      </a>
    </aside>
  );
}
