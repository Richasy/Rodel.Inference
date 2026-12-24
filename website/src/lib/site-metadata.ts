import type { Metadata } from 'next';
import { localized, stripLocale, type Locale } from './navigation';

export function pageAlternates(pathname: string, locale: Locale): Metadata['alternates'] {
  const base = stripLocale(pathname);
  const en = base === '/' ? '/' : `${base}/`;
  const zh = `${localized(base, 'zh').replace(/\/$/, '')}/`;
  return {
    canonical: locale === 'zh' ? zh : en,
    languages: {
      en,
      'zh-CN': zh,
      'x-default': en,
    },
  };
}
