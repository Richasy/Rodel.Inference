import type { ReactNode } from 'react';
import { highlight } from 'fumadocs-core/highlight';

export interface RenderedShowcaseTab {
  id: string;
  labelEn: string;
  labelZh: string;
  captionEn: string;
  captionZh: string;
  badge: string;
  copyText: string;
  footerLeftEn: string;
  footerLeftZh: string;
  footerRightEn: string;
  footerRightZh: string;
  icon: 'terminal' | 'sdk' | 'http' | 'service';
  rendered: ReactNode;
}

const sdkSnippet = `using Microsoft.Extensions.AI;
using Rodel.Inference;

// Attaches to a running rin service, or hosts an Embedded control plane.
await using var engine = await InferenceEngine.CreateAsync();
Console.WriteLine(engine.Resolution.Explanation);

using var chat = await engine.GetChatClientAsync(
    "hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0");

await foreach (var update in chat.GetStreamingResponseAsync("Say hello."))
{
    Console.Write(update.Text);
}`;

function CliOutput() {
  return (
    <pre className="showcase-code">
      <code>
        <span className="tok-prompt">&gt;</span>{' '}
        <span className="tok-cmd">rin run</span>{' '}
        <span className="tok-ref">hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0</span>
        {'\n\n  '}
        <span className="tok-sec">Model</span>
        {'\n    '}
        <span className="tok-ink">ggml-org/Qwen3-0.6B-GGUF</span>{' '}
        <span className="tok-muted">@ b5f37287 · Qwen3-0.6B-Q4_0.gguf</span>
        {'\n    '}
        <span className="tok-num">409 MB</span>{' '}
        <span className="tok-muted">· apache-2.0 · base Qwen/Qwen3-0.6B</span>
        {'\n    Qwen3-0.6B-Q4_0.gguf '}
        <span className="tok-bar">[====================]</span>{' '}
        <span className="tok-ok">100%</span>{' '}
        <span className="tok-num">409 MB</span>
        {'\n    '}
        <span className="tok-ok">sha256 verified</span>
        {'\n  '}
        <span className="tok-sec">Plan</span>
        {'\n    context '}
        <span className="tok-num">2048</span>
        <span className="tok-muted"> · layers </span>
        <span className="tok-ref">auto</span>
        <span className="tok-muted"> · weights </span>
        <span className="tok-num">409 MB</span>
        {'\n  '}
        <span className="tok-sec">Worker</span>
        {'\n    '}
        <span className="tok-ok">ready in 3.0s</span>
        {'\n\n'}
        <span className="tok-prompt">❯❯❯</span>
      </code>
    </pre>
  );
}

function HttpOutput() {
  const routes = [
    ['POST', '/v1/chat/completions', 'OpenAI chat, streaming and complete'],
    ['POST', '/v1/responses       ', 'OpenAI responses, streaming and complete'],
    ['POST', '/v1/messages        ', 'Anthropic messages, streaming and complete'],
    ['POST', '/v1/embeddings      ', 'OpenAI embeddings, float or base64'],
    ['POST', '/v1/audio/speech    ', 'OpenAI text-to-speech, complete WAV'],
    ['POST', '/v1/rerank          ', 'cross-encoder reranking, Jina or TEI'],
  ] as const;

  return (
    <pre className="showcase-code">
      <code>
        <span className="tok-prompt">&gt;</span>{' '}
        <span className="tok-cmd">rin serve</span>
        {'\n\n  '}
        <span className="tok-sec">Control plane</span>
        {'\n    listening on '}
        <span className="tok-ref">http://127.0.0.1:11922</span>
        {'\n    '}
        <span className="tok-muted">no api key: this machine only</span>
        {'\n    '}
        <span className="tok-muted">
          models C:\Users\&lt;user&gt;\AppData\Local\Rodel.Inference\models
        </span>
        {'\n\n  '}
        <span className="tok-sec">Endpoints</span>
        {routes.map(([method, path, desc]) => (
          <span key={path}>
            {'\n    '}
            <span className="tok-method">{method}</span>{' '}
            <span className="tok-route">{path}</span>
            {'   '}
            <span className="tok-muted">{desc}</span>
          </span>
        ))}
      </code>
    </pre>
  );
}

function ServiceOutput() {
  return (
    <pre className="showcase-code">
      <code>
        <span className="tok-comment">
          # Elevated prompt, from a machine-wide path (e.g. C:\Program Files\Rodel.Inference)
        </span>
        {'\n'}
        <span className="tok-prompt">&gt;</span>{' '}
        <span className="tok-cmd">rin service install</span>
        {'\n\n  '}
        <span className="tok-sec">Service</span>
        {'\n    '}
        <span className="tok-muted">name      </span>
        <span className="tok-ink">RodelInference</span>
        {'\n    '}
        <span className="tok-muted">account   </span>
        <span className="tok-ref">NT AUTHORITY\LocalService</span>
        {'\n    '}
        <span className="tok-muted">endpoint  </span>
        <span className="tok-route">http://127.0.0.1:11922/</span>
        {'\n  '}
        <span className="tok-sec">Installed</span>
        {'\n    '}
        <span className="tok-muted">start it with:  </span>
        <span className="tok-cmd">Start-Service</span> RodelInference
        {'\n    '}
        <span className="tok-muted">stop it with:   </span>
        <span className="tok-cmd">Stop-Service</span> RodelInference
        {'\n    '}
        <span className="tok-muted">check it with:  </span>
        <span className="tok-cmd">rin doctor</span>
      </code>
    </pre>
  );
}

export async function buildShowcaseTabs(): Promise<RenderedShowcaseTab[]> {
  const sdkHighlighted = await highlight(sdkSnippet, {
    lang: 'csharp',
    defaultColor: false,
    themes: {
      light: 'github-light',
      dark: 'github-dark',
    },
  });

  return [
    {
      id: 'cli',
      labelEn: 'CLI · rin run',
      labelZh: 'CLI · rin run',
      captionEn: 'RECORDED FIRST-RUN OUTPUT',
      captionZh: '实测首次运行输出',
      badge: 'NATIVEAOT · ZERO RUNTIME',
      copyText: 'rin run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0',
      footerLeftEn: 'Verified SHA-256 · Hugging Face & ModelScope',
      footerLeftZh: 'SHA-256 摘要校验 · 支持 Hugging Face 与 ModelScope',
      footerRightEn: 'Windows x64 primary',
      footerRightZh: 'Windows x64 优先验证',
      icon: 'terminal',
      rendered: <CliOutput />,
    },
    {
      id: 'sdk',
      labelEn: '.NET SDK',
      labelZh: '.NET SDK',
      captionEn: 'MICROSOFT.EXTENSIONS.AI · EMBEDDED OR CLIENT',
      captionZh: 'MICROSOFT.EXTENSIONS.AI · 自动切换双模式',
      badge: 'NUGET · RODEL.INFERENCE',
      copyText: sdkSnippet,
      footerLeftEn: 'IChatClient · IEmbeddingGenerator · ITextToSpeechClient',
      footerLeftZh: 'IChatClient · IEmbeddingGenerator · ITextToSpeechClient',
      footerRightEn: 'IsAotCompatible = true',
      footerRightZh: '全库支持 NativeAOT',
      icon: 'sdk',
      rendered: <div className="showcase-code showcase-shiki">{sdkHighlighted}</div>,
    },
    {
      id: 'http',
      labelEn: 'HTTP Server',
      labelZh: 'HTTP 服务',
      captionEn: 'RECORDED RIN SERVE STARTUP',
      captionZh: '实测 RIN SERVE 启动输出',
      badge: '127.0.0.1:11922',
      copyText: 'rin serve',
      footerLeftEn: 'Golden byte protocol tests · Shared scheduler',
      footerLeftZh: '逐字节黄金协议快照验证 · 统一调度器',
      footerRightEn: 'Non-loopback requires API key',
      footerRightZh: '非回环监听强制 API Key',
      icon: 'http',
      rendered: <HttpOutput />,
    },
    {
      id: 'service',
      labelEn: 'Windows Service',
      labelZh: 'Windows 服务',
      captionEn: 'RECORDED SERVICE INSTALL OUTPUT',
      captionZh: '实测 WINDOWS 服务安装输出',
      badge: 'LOCALSERVICE · JOB OBJECT',
      copyText: 'rin service install\nStart-Service RodelInference',
      footerLeftEn: 'Session 0 GPU measured · Read-only model store',
      footerLeftZh: 'Session 0 GPU 实测可用 · 模型库只读授权',
      footerRightEn: 'Optional observer: rin-tray',
      footerRightZh: '可选观察托盘：rin-tray',
      icon: 'service',
      rendered: <ServiceOutput />,
    },
  ];
}
