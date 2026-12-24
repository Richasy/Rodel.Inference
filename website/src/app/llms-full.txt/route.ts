import { buildLlmsFull } from '@/lib/source';

export const dynamic = 'force-static';

export async function GET() {
  return new Response(await buildLlmsFull('en'), {
    headers: { 'Content-Type': 'text/plain; charset=utf-8' },
  });
}
