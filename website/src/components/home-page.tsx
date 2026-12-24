import Link from 'next/link';
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Cpu,
  Download,
  Globe,
  HardDrive,
  Layers,
  Package,
  Server,
  ShieldCheck,
  Terminal,
} from 'lucide-react';
import { localized, type Locale } from '@/lib/navigation';
import { nugetUrl, releasesUrl } from '@/lib/shared';
import { CodeShowcase } from './code-showcase';
import { buildShowcaseTabs } from './code-showcase-data';

const scenarios = [
  {
    icon: Terminal,
    href: '/docs/guide/quickstart',
    en: 'Terminal CLI (rin)',
    zh: '终端命令行（rin）',
    descEn:
      'Pull, verify, plan memory, and chat or synthesize speech from one self-contained NativeAOT binary.',
    descZh:
      '单个 NativeAOT 可执行文件即可完成模型拉取、摘要校验、显存规划、终端对话与语音合成。',
  },
  {
    icon: Globe,
    href: '/docs/guide/server',
    en: 'Local OpenAI & Anthropic Server',
    zh: '本地 OpenAI / Anthropic 服务',
    descEn:
      'Serve Chat Completions, Responses, Anthropic Messages, Embeddings, Audio Speech, and Rerank from one scheduler.',
    descZh:
      '在单一调度器前原生渲染 Chat Completions、Responses、Anthropic Messages、Embeddings、Speech 与 Rerank。',
  },
  {
    icon: Package,
    href: '/docs/guide/dotnet',
    en: 'Dual-Mode .NET SDK',
    zh: '双模式 .NET SDK',
    descEn:
      'Use Microsoft.Extensions.AI (IChatClient, IEmbeddingGenerator, ITextToSpeechClient) in Client or Embedded mode.',
    descZh:
      '通过 Microsoft.Extensions.AI 标准接口接入应用，自动连接共享服务或回退至应用内 Embedded 控制平面。',
  },
  {
    icon: Server,
    href: '/docs/guide/service',
    en: 'Windows Service & Tray',
    zh: 'Windows 服务与托盘',
    descEn:
      'Run as least-privilege LocalService with verified Session 0 GPU access, plus an observer-only tray icon.',
    descZh:
      '以最小权限 LocalService 运行常驻服务（实测 Session 0 可用 GPU），配合只观察不强占的托盘图标。',
  },
];

const pillars = [
  {
    icon: ShieldCheck,
    href: '/docs/guide/backend',
    en: 'Isolated Native Workers',
    zh: '原生 Worker 进程隔离',
    descEn:
      'llama.cpp, ONNX Runtime GenAI, and audio.cpp never load into your app or daemon process. Windows Job Objects reap entire process trees on unload or exit.',
    descZh:
      'llama.cpp、ONNX Runtime GenAI 与 audio.cpp 绝不加载进控制平面或宿主应用地址空间；通过 Windows Job Object 彻底回收进程树，单次驱动崩溃不会拖垮宿主。',
  },
  {
    icon: HardDrive,
    href: '/docs/guide/model-references',
    en: 'Dual Registries & SHA-256 Provenance',
    zh: '双注册表与 SHA-256 溯源',
    descEn:
      'Treat Hugging Face and ModelScope as peers. Every weight shard and backend archive is digest-verified before storage, with immutable revisions and license records.',
    descZh:
      '平等支持 Hugging Face 与 ModelScope。每个模型分片与后端压缩包均先校验摘要再落盘，完整记录不可变提交版本、基础模型与许可同意状态。',
  },
  {
    icon: Cpu,
    href: '/docs/guide/memory',
    en: 'Measured Memory & Unified Scheduling',
    zh: '实测显存与统一调度',
    descEn:
      'Predict fit before loading, reconcile against actual device allocation after loading, reuse warm workers across clients, and enforce keep-alive and bounded crash backoff.',
    descZh:
      '加载前基于模型头与硬件画像预测显存，加载后以实测值对账；多客户端复用同一份驻留权重，提供保活回收、按需卸载与有界崩溃退避。',
  },
  {
    icon: Layers,
    href: '/docs/guide/decoding',
    en: 'Explicit Control, Zero Silent Magic',
    zh: '显式控制，拒绝静默猜测',
    descEn:
      'Qualified model references, transparent mode resolution, opt-in FP8 KV cache and speculative decoding, and clear refusals when an option or protocol feature is unsupported.',
    descZh:
      '坚持完整模型引用、透明的模式决策报告、显式启用的 FP8 KV 与投机解码，不支持的参数与协议语义直接拒绝而不是悄悄忽略。',
  },
];

const quickLinks = [
  { href: '/docs/guide/install', en: 'Install CLI & .NET SDK', zh: '安装 CLI 与 .NET SDK' },
  { href: '/docs/guide/quickstart', en: 'Run your first model in one command', zh: '一条命令运行第一个模型' },
  { href: '/docs/guide/model-references', en: 'Understand hf: / ms: model references', zh: '理解 hf: / ms: 模型引用格式' },
  { href: '/docs/guide/storage', en: 'Move model & backend storage off C:\\', zh: '将模型与后端目录迁移出 C 盘' },
  { href: '/docs/guide/dotnet', en: 'Embed local AI in a .NET 10 app', zh: '在 .NET 10 应用中嵌入本地 AI' },
  { href: '/docs/guide/server', en: 'Connect OpenAI / Anthropic clients', zh: '对接 OpenAI / Anthropic 客户端' },
  { href: '/docs/guide/profiles', en: 'Create reusable model profiles', zh: '编写可复用的模型配置档' },
  { href: '/docs/guide/speech', en: 'Synthesize speech with audio.cpp', zh: '使用 audio.cpp 进行语音合成' },
  { href: '/docs/guide/service', en: 'Install the Windows Service & tray', zh: '安装 Windows 服务与托盘图标' },
  { href: '/docs/reference/cli', en: 'Browse all 17 CLI commands', zh: '查阅全部 17 个 CLI 命令' },
  { href: '/docs/reference/http-api', en: 'Check the 13 HTTP endpoints', zh: '查阅全部 13 个 HTTP 端点' },
  { href: '/docs/reference/faq', en: 'Troubleshoot common issues', zh: '常见问题与排障' },
];

export async function HomePage({ locale }: { locale: Locale }) {
  const zh = locale === 'zh';
  const t = (en: string, cn: string) => (zh ? cn : en);
  const url = (href: string) => localized(href, locale);
  const showcaseTabs = await buildShowcaseTabs();

  return (
    <main id="main-content">
      <section className="home-hero">
        <div className="hero-grid" aria-hidden="true" />
        <div className="hero-topline">
          <span>
            <span className="status-dot" />
            {t('OPEN SOURCE · PREVIEW · MIT LICENSE', '开源预览版 · MIT 许可证')}
          </span>
          <Link href={url('/docs/reference/about')}>
            {t('Validation & security boundaries', '验证范围与安全边界')}
            <ArrowUpRight size={13} />
          </Link>
        </div>

        <div className="hero-layout">
          <div className="hero-copy">
            <div className="eyebrow">
              <span className="pixel-plus" />
              RODEL.INFERENCE / .NET 10 + NATIVEAOT
            </div>
            <h1>
              {t('Local models.', '本地模型，')}
              <br />
              {t('Native workers.', '原生 Worker，')}
              <br />
              {t('One .NET API.', '统一 .NET API。')}
            </h1>
            <p>
              {t(
                'A Windows-first operating layer for local AI. Supervise isolated llama.cpp, ONNX Runtime GenAI, and audio.cpp workers through one CLI, one resident daemon, or one Microsoft.Extensions.AI package.',
                '面向 .NET 的 Windows 优先本地 AI 操作层。用同一个 CLI、同一个常驻推理服务或同一个 Microsoft.Extensions.AI NuGet 包，统一监管隔离的 llama.cpp、ONNX Runtime GenAI 与 audio.cpp 原生 Worker。',
              )}
            </p>
            <div className="hero-buttons">
              <Link className="button primary" href={url('/docs/guide/quickstart')}>
                <BookOpen size={16} />
                {t('Get started', '快速开始')}
                <ArrowRight size={16} />
              </Link>
              <a
                className="button secondary"
                href={releasesUrl}
                target="_blank"
                rel="noreferrer"
              >
                <Download size={16} />
                {t('GitHub Releases', '下载发行版')}
              </a>
              <a
                className="text-link"
                href={nugetUrl}
                target="_blank"
                rel="noreferrer"
              >
                NuGet
                <ArrowUpRight size={14} />
              </a>
            </div>
            <div className="hero-notes">
              <span>Windows x64 primary</span>
              <span>.NET 10 · NativeAOT</span>
              <span>OpenAI + Anthropic + MEAI</span>
            </div>
          </div>

          <CodeShowcase locale={locale} tabs={showcaseTabs} />
        </div>

        <div className="hero-foot">
          <span>
            {t(
              'Download rin.exe from GitHub Releases, add Rodel.Inference from NuGet, or build from source.',
              '可从 GitHub Releases 获取 rin.exe、从 NuGet 安装 Rodel.Inference，或直接从源码构建。',
            )}
          </span>
          <a href="#scenarios" className="scroll-hint">
            {t('Explore capabilities', '浏览核心用法')}
            <span>↓</span>
          </a>
        </div>
      </section>

      <section id="scenarios" className="content-width section-block">
        <div className="section-heading">
          <div>
            <div className="eyebrow">01 / {t('FOUR ENTRY POINTS', '四种使用方式')}</div>
            <h2>{t('Start with the workflow you need', '从你的实际场景切入')}</h2>
          </div>
          <p>
            {t(
              'Use the CLI directly, share one local service across tools, or embed the engine inside your .NET app.',
              '可以直接终端对话、为各类客户端提供本地 HTTP 服务，或直接嵌入 .NET 应用。',
            )}
          </p>
        </div>
        <div className="scenario-grid">
          {scenarios.map((item) => {
            const Icon = item.icon;
            return (
              <Link key={item.href} href={url(item.href)} className="scenario-card">
                <div className="scenario-icon">
                  <Icon size={20} strokeWidth={1.75} />
                </div>
                <h3>
                  {zh ? item.zh : item.en}
                  <ArrowUpRight size={15} />
                </h3>
                <p>{zh ? item.descZh : item.descEn}</p>
              </Link>
            );
          })}
        </div>
      </section>

      <section className="content-width section-block">
        <div className="section-heading">
          <div>
            <div className="eyebrow">02 / {t('ARCHITECTURE', '架构设计')}</div>
            <h2>{t('Why an operating layer above the engine', '为什么是引擎之上的操作层')}</h2>
          </div>
          <p>
            {t(
              'Inference kernels move fast and crash hard. Supervision, provenance, scheduling, and wire protocols belong in a disciplined control plane.',
              '推理内核迭代极快且原生故障不可捕获；进程隔离、摘要溯源、显存调度与协议渲染应当归属稳定的 C# 控制平面。',
            )}
          </p>
        </div>

        <div className="arch-diagram" aria-label={t('Rodel.Inference architecture', 'Rodel.Inference 架构图')}>
          <div className="arch-tier">
            <span className="arch-label">{t('CALLERS', '调用方')}</span>
            <div className="arch-boxes">
              <div className="arch-box">
                <strong>{t('.NET Applications', '.NET 应用')}</strong>
                <span>Microsoft.Extensions.AI</span>
              </div>
              <div className="arch-box">
                <strong>{t('Terminal & HTTP Clients', '终端与 HTTP 客户端')}</strong>
                <span>rin CLI · OpenAI / Anthropic SDKs</span>
              </div>
            </div>
          </div>
          <div className="arch-arrow" aria-hidden="true">↓</div>
          <div className="arch-tier">
            <span className="arch-label">{t('C# CONTROL PLANE', 'C# 控制平面')}</span>
            <div className="arch-boxes">
              <div className="arch-box accent-box">
                <strong>InferenceEngine (Client / Embedded)</strong>
                <span>{t('Auto-discovers daemon via daemon.json or hosts locally', '通过 daemon.json 自动附着服务或本进程托管')}</span>
              </div>
              <div className="arch-box accent-box">
                <strong>rin serve / Windows Service</strong>
                <span>{t('CAS Store · Memory Planner · Scheduler · 3 Wire Surfaces', 'CAS 存储 · 显存规划 · 统一调度 · 三大协议面')}</span>
              </div>
            </div>
          </div>
          <div className="arch-arrow" aria-hidden="true">↓ {t('Process boundary (Windows Job Object)', '进程边界（Windows Job Object 进程树监管）')}</div>
          <div className="arch-tier">
            <span className="arch-label">{t('ISOLATED NATIVE WORKERS', '隔离的原生 Worker 进程')}</span>
            <div className="arch-boxes three-col">
              <div className="arch-box worker-box">
                <strong>llama.cpp</strong>
                <span>GGUF · Chat · Vision · Embed · Rerank</span>
              </div>
              <div className="arch-box worker-box">
                <strong>ONNX Runtime GenAI</strong>
                <span>{t('CUDA-first worker · NPU probe', 'CUDA 优先独立 Worker · NPU 探测')}</span>
              </div>
              <div className="arch-box worker-box">
                <strong>audio.cpp v0.9.9</strong>
                <span>Qwen3-TTS · IndexTTS 2.5 · VoxCPM2 · CosyVoice3</span>
              </div>
            </div>
          </div>
        </div>

        <div className="pillar-list">
          {pillars.map((pillar) => {
            const Icon = pillar.icon;
            return (
              <div className="feature-row" key={pillar.href}>
                <Icon size={20} strokeWidth={1.75} />
                <div>
                  <h3>{zh ? pillar.zh : pillar.en}</h3>
                  <p>{zh ? pillar.descZh : pillar.descEn}</p>
                </div>
                <Link
                  href={url(pillar.href)}
                  aria-label={zh ? pillar.zh : pillar.en}
                >
                  <ArrowRight size={17} />
                </Link>
              </div>
            );
          })}
        </div>
      </section>

      <section className="content-width quick-section">
        <div>
          <div className="eyebrow">03 / {t('TASK INDEX', '按需查文档')}</div>
          <h2>{t('Find the right guide', '按你想做的事直接进入')}</h2>
          <p className="quick-intro">
            {t(
              'Every guide documents real implemented behavior, real console output, and the exact validation boundaries.',
              '每篇文档均基于真实实现与真实终端输出编写，明确区分已验证行为与当前边界。',
            )}
          </p>
          <div className="quick-cta">
            <Link className="button primary" href={url('/docs')}>
              {t('Browse full documentation', '浏览全部文档')}
              <ArrowRight size={16} />
            </Link>
          </div>
        </div>
        <div className="quick-links">
          {quickLinks.map((item) => (
            <Link key={item.href} href={url(item.href)}>
              <span>{zh ? item.zh : item.en}</span>
              <ArrowRight size={15} />
            </Link>
          ))}
        </div>
      </section>
    </main>
  );
}
