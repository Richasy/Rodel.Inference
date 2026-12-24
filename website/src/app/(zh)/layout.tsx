import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { Footer, Header } from '@/components/site-shell';
import { siteOrigin } from '@/lib/shared';
import '@/app/global.css';

export const metadata: Metadata = {
  metadataBase: new URL(siteOrigin),
  title: {
    default: 'Rodel.Inference · 本地模型，原生 Worker，统一 .NET API',
    template: '%s · Rodel.Inference 文档',
  },
  description:
    'Windows 优先的 .NET 本地 AI 操作层：NativeAOT CLI、OpenAI 与 Anthropic 常驻推理服务，以及双模式 Microsoft.Extensions.AI SDK，统一监管隔离的 llama.cpp、ONNX Runtime GenAI 与 audio.cpp Worker。',
  robots: { index: true, follow: true },
  icons: { icon: '/favicon.png', apple: '/icon.png' },
};

const themeScript =
  "try{var t=localStorage.getItem('rin-docs-theme');if(!t&&window.matchMedia&&window.matchMedia('(prefers-color-scheme:dark)').matches)t='dark';document.documentElement.dataset.theme=t||'light';}catch{}";

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="zh-CN" suppressHydrationWarning data-scroll-behavior="smooth">
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>
        <a className="skip-link" href="#main-content">
          跳到正文
        </a>
        <Header />
        {children}
        <Footer locale="zh" />
      </body>
    </html>
  );
}
