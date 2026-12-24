import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { Footer, Header } from '@/components/site-shell';
import { siteOrigin } from '@/lib/shared';
import '@/app/global.css';

export const metadata: Metadata = {
  metadataBase: new URL(siteOrigin),
  title: {
    default: 'Rodel.Inference · Local models. Native workers. One .NET API.',
    template: '%s · Rodel.Inference Docs',
  },
  description:
    'A Windows-first local AI operating layer for .NET: NativeAOT CLI, OpenAI & Anthropic resident daemon, and dual-mode Microsoft.Extensions.AI SDK supervising isolated llama.cpp, ONNX Runtime GenAI, and audio.cpp workers.',
  robots: { index: true, follow: true },
  icons: { icon: '/favicon.png', apple: '/icon.png' },
};

const themeScript =
  "try{var t=localStorage.getItem('rin-docs-theme');if(!t&&window.matchMedia&&window.matchMedia('(prefers-color-scheme:dark)').matches)t='dark';document.documentElement.dataset.theme=t||'light';}catch{}";

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning data-scroll-behavior="smooth">
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>
        <a className="skip-link" href="#main-content">
          Skip to content
        </a>
        <Header />
        {children}
        <Footer locale="en" />
      </body>
    </html>
  );
}
