import type { Metadata } from 'next';
import { HomePage } from '@/components/home-page';
import { pageAlternates } from '@/lib/site-metadata';

export const metadata: Metadata = {
  alternates: pageAlternates('/', 'en'),
};

export default function Page() {
  return <HomePage locale="en" />;
}
