import type { MetadataRoute } from 'next';
import { localized, navigation } from '@/lib/navigation';
import { siteOrigin } from '@/lib/shared';

export const dynamic = 'force-static';

export default function sitemap(): MetadataRoute.Sitemap {
  const paths = [
    '/',
    ...navigation.flatMap((group) => group.items.map((item) => item.url)),
  ];

  return paths.flatMap((pathname) => {
    const en = `${siteOrigin}${pathname === '/' ? '/' : `${pathname.replace(/\/$/, '')}/`}`;
    const zh = `${siteOrigin}${localized(pathname, 'zh').replace(/\/$/, '')}/`;
    const alternates = { languages: { en, 'zh-CN': zh } };
    return [
      { url: en, alternates },
      { url: zh, alternates },
    ];
  });
}
