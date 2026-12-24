export type Locale = 'en' | 'zh';

export interface NavItem {
  url: string;
  en: string;
  zh: string;
}

export interface NavGroup {
  number: string;
  en: string;
  zh: string;
  items: NavItem[];
}

/**
 * Single source of truth for sidebar grouping, breadcrumbs, prev/next links,
 * sitemap entries, and static validation.
 */
export const navigation: NavGroup[] = [
  {
    number: '01',
    en: 'Getting started',
    zh: '快速上手',
    items: [
      { url: '/docs', en: 'Overview', zh: '文档导读' },
      { url: '/docs/guide/install', en: 'Installation & requirements', zh: '安装与环境要求' },
      { url: '/docs/guide/quickstart', en: 'Quickstart', zh: '快速开始' },
      { url: '/docs/guide/output', en: 'Reading the output', zh: '读懂终端输出' },
    ],
  },
  {
    number: '02',
    en: 'Models & CLI',
    zh: '模型与 CLI',
    items: [
      { url: '/docs/guide/model-references', en: 'Model references', zh: '模型引用' },
      { url: '/docs/guide/storage', en: 'Storage', zh: '存储位置' },
      { url: '/docs/guide/profiles', en: 'Profiles', zh: '配置档' },
      { url: '/docs/guide/network', en: 'Proxies & mirrors', zh: '代理、镜像与受限网络' },
    ],
  },
  {
    number: '03',
    en: 'Server & protocols',
    zh: '推理服务与协议',
    items: [
      { url: '/docs/guide/server', en: 'The server', zh: 'HTTP 服务' },
      { url: '/docs/guide/responses', en: 'OpenAI Responses', zh: 'OpenAI Responses 协议' },
      { url: '/docs/guide/anthropic', en: 'Anthropic Messages', zh: 'Anthropic Messages 协议' },
      { url: '/docs/guide/vision', en: 'Images & audio', zh: '图像与音频输入' },
      { url: '/docs/guide/rerank', en: 'Reranking', zh: '重排序' },
      { url: '/docs/guide/speech', en: 'Speech synthesis', zh: '语音合成' },
    ],
  },
  {
    number: '04',
    en: '.NET SDK',
    zh: '.NET SDK',
    items: [
      { url: '/docs/guide/dotnet', en: 'The .NET package', zh: 'Rodel.Inference .NET 包' },
    ],
  },
  {
    number: '05',
    en: 'Backends & performance',
    zh: '后端与性能',
    items: [
      { url: '/docs/guide/backend', en: 'Backends & verification', zh: '后端与完整性校验' },
      { url: '/docs/guide/memory', en: 'Memory & fit', zh: '显存规划与适配' },
      { url: '/docs/guide/scheduling', en: 'Scheduling', zh: '调度与驻留' },
      { url: '/docs/guide/decoding', en: 'Cache precision & decoding', zh: '缓存精度与投机解码' },
      { url: '/docs/guide/onnx', en: 'ONNX models', zh: 'ONNX 模型' },
      { url: '/docs/guide/npu', en: 'NPU', zh: 'NPU 检测' },
    ],
  },
  {
    number: '06',
    en: 'Windows hosting',
    zh: 'Windows 托管与运维',
    items: [
      { url: '/docs/guide/service', en: 'Running as a service', zh: 'Windows 服务' },
      { url: '/docs/guide/tray', en: 'The tray icon', zh: '托盘图标' },
      { url: '/docs/guide/logs', en: 'Logs & diagnostics', zh: '日志与诊断' },
    ],
  },
  {
    number: '07',
    en: 'Reference & help',
    zh: '参考与帮助',
    items: [
      { url: '/docs/reference/cli', en: 'CLI reference', zh: 'CLI 命令参考' },
      { url: '/docs/reference/http-api', en: 'HTTP API reference', zh: 'HTTP API 速查' },
      { url: '/docs/reference/faq', en: 'FAQ & troubleshooting', zh: '常见问题与排障' },
      { url: '/docs/reference/about', en: 'About & security', zh: '关于与安全边界' },
    ],
  },
];

export function localized(url: string, locale: Locale): string {
  if (!url.startsWith('/')) return url;
  if (locale === 'zh') {
    return url === '/' ? '/zh' : `/zh${url}`;
  }
  return url;
}

export function stripLocale(pathname: string): string {
  const normalized = pathname.replace(/\/+$/, '') || '/';
  if (normalized === '/zh') return '/';
  if (normalized.startsWith('/zh/')) return normalized.slice(3);
  return normalized;
}

export function toOppositeLocalePath(pathname: string, currentLocale: Locale): string {
  const base = stripLocale(pathname);
  const nextLocale: Locale = currentLocale === 'zh' ? 'en' : 'zh';
  const target = localized(base, nextLocale);
  return target.endsWith('/') ? target : `${target}/`;
}

export function getNavigation(locale: Locale) {
  return navigation.map((group) => ({
    number: group.number,
    title: locale === 'zh' ? group.zh : group.en,
    items: group.items.map((item) => ({
      title: locale === 'zh' ? item.zh : item.en,
      url: localized(item.url, locale),
      canonicalPath: item.url,
    })),
  }));
}

export function getAllPages(locale: Locale) {
  return getNavigation(locale).flatMap((group) =>
    group.items.map((item) => ({
      ...item,
      group: group.title,
    })),
  );
}
