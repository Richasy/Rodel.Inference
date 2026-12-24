import type { ReactNode } from 'react';
import { DocsSidebar } from '@/components/docs-sidebar';

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <div className="docs-layout">
      <DocsSidebar locale="zh" />
      {children}
    </div>
  );
}
