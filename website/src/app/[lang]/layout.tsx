import '../global.css';
import { defineI18nUI } from 'fumadocs-ui/i18n';
import { Inter } from 'next/font/google';
import { I18nShell } from '@/components/i18n-shell';
import { i18n } from '@/lib/i18n';

const inter = Inter({
  subsets: ['latin'],
});

// The translation table is the second argument itself; fumadocs 16 removed the `translations`
// wrapper that older examples show.
const { provider } = defineI18nUI(i18n, {
  en: {
    displayName: 'English',
  },
  zh: {
    displayName: '简体中文',
    toc: '目录',
    search: '搜索文档',
    lastUpdate: '最后更新于',
    searchNoResult: '没有结果',
    previousPage: '上一页',
    nextPage: '下一页',
    chooseLanguage: '选择语言',
    chooseTheme: '选择主题',
    editOnGithub: '在 GitHub 上编辑',
    tocNoHeadings: '本页没有标题',
  },
});

/**
 * This is the root layout, despite sitting under a dynamic segment, and there must be no
 * `app/layout.tsx` above it. The official fumadocs i18n setup has none: an extra pass-through
 * layer would leave `<html>` and `<body>` rendering inside a non-root layout for no benefit.
 */
export default async function Layout({ params, children }: LayoutProps<'/[lang]'>) {
  const { lang } = await params;

  return (
    <html lang={lang} className={inter.className} suppressHydrationWarning>
      <body className="flex flex-col min-h-screen">
        <I18nShell i18nProps={provider(lang)}>{children}</I18nShell>
      </body>
    </html>
  );
}