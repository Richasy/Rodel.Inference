import type { Metadata } from 'next';
import { notFound } from 'next/navigation';
import { DocumentationPage } from '@/components/documentation-page';
import { source } from '@/lib/source';
import { pageAlternates } from '@/lib/site-metadata';

export default async function Page(props: { params: Promise<{ slug?: string[] }> }) {
  const { slug } = await props.params;
  return <DocumentationPage slug={slug} locale="en" />;
}

export function generateStaticParams() {
  return source.getPages('en').map((page) => ({ slug: page.slugs }));
}

export async function generateMetadata(props: {
  params: Promise<{ slug?: string[] }>;
}): Promise<Metadata> {
  const { slug } = await props.params;
  const page = source.getPage(slug, 'en');
  if (!page) notFound();

  return {
    title: page.data.title,
    description: page.data.description,
    alternates: pageAlternates(page.url, 'en'),
  };
}
