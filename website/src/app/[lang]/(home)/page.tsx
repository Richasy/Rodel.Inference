import Link from 'next/link';

const copy = {
  en: {
    tagline: 'The local model operating layer for .NET.',
    body: 'A resident inference service with a CLI, and a NuGet core package other applications embed.',
    cta: 'Read the documentation',
  },
  zh: {
    tagline: '.NET 的本地模型操作层。',
    body: '一个常驻推理服务 + CLI，以及可被其它应用引用的 NuGet 核心包。',
    cta: '阅读文档',
  },
} as const;

export default async function HomePage({ params }: PageProps<'/[lang]'>) {
  const { lang } = await params;
  const text = copy[lang as keyof typeof copy] ?? copy.en;

  return (
    <div className="flex flex-col justify-center text-center flex-1 gap-4">
      <h1 className="text-3xl font-bold">Rodel.Inference</h1>
      <p className="text-fd-muted-foreground">{text.tagline}</p>
      <p className="text-fd-muted-foreground max-w-xl mx-auto">{text.body}</p>
      <Link href={`/${lang}/docs`} className="font-medium underline">
        {text.cta}
      </Link>
    </div>
  );
}