import type { Metadata } from 'next';
import { HomePage } from '@/components/home-page';
import { pageAlternates } from '@/lib/site-metadata';

export const metadata: Metadata = {
  alternates: pageAlternates('/zh', 'zh'),
};

export default function Page() {
  return <HomePage locale="zh" />;
}
