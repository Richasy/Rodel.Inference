'use client';

import { useState } from 'react';
import { Check, Copy, Cpu, Globe, Server, Terminal } from 'lucide-react';
import type { Locale } from '@/lib/navigation';
import type { RenderedShowcaseTab } from './code-showcase-data';

function TabIcon({ kind }: { kind: RenderedShowcaseTab['icon'] }) {
  switch (kind) {
    case 'terminal':
      return <Terminal size={14} />;
    case 'sdk':
      return <Cpu size={14} />;
    case 'http':
      return <Globe size={14} />;
    case 'service':
      return <Server size={14} />;
  }
}

export function CodeShowcase({
  locale,
  tabs,
}: {
  locale: Locale;
  tabs: RenderedShowcaseTab[];
}) {
  const [activeId, setActiveId] = useState(tabs[0].id);
  const [copied, setCopied] = useState(false);
  const zh = locale === 'zh';
  const current = tabs.find((t) => t.id === activeId) ?? tabs[0];

  async function copySnippet() {
    try {
      await navigator.clipboard.writeText(current.copyText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard may be unavailable.
    }
  }

  return (
    <div className="hero-product">
      <div className="product-caption">
        <span className="small-square" />
        <span>{zh ? current.captionZh : current.captionEn}</span>
        <span>{current.badge}</span>
      </div>
      <div className="product-frame showcase-frame">
        <div
          className="showcase-tabs"
          role="tablist"
          aria-label={zh ? '使用方式切换' : 'Usage modes'}
        >
          {tabs.map((tab) => {
            const active = tab.id === current.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={active ? 'showcase-tab active' : 'showcase-tab'}
                onClick={() => {
                  setActiveId(tab.id);
                  setCopied(false);
                }}
              >
                <TabIcon kind={tab.icon} />
                <span>{zh ? tab.labelZh : tab.labelEn}</span>
              </button>
            );
          })}
          <button
            type="button"
            className="showcase-copy"
            onClick={copySnippet}
            aria-label={zh ? '复制示例命令' : 'Copy snippet'}
            title={zh ? '复制示例命令' : 'Copy snippet'}
          >
            {copied ? <Check size={14} /> : <Copy size={14} />}
            <span>{copied ? (zh ? '已复制' : 'Copied') : (zh ? '复制' : 'Copy')}</span>
          </button>
        </div>
        {current.rendered}
      </div>
      <div className="product-bottom">
        <span>{zh ? current.footerLeftZh : current.footerLeftEn}</span>
        <span>
          {zh ? current.footerRightZh : current.footerRightEn}
          <span className="inline-pixels">▪ ▪ ▪</span>
        </span>
      </div>
    </div>
  );
}
