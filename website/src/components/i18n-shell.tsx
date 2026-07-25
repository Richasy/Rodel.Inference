'use client';

import { RootProvider } from 'fumadocs-ui/provider/next';
import type { ComponentProps } from 'react';
import type { ReactNode } from 'react';
import { i18n } from '@/lib/i18n';

/**
 * Wraps the fumadocs provider so switching language performs a full page load.
 *
 * The default behaviour is a client-side transition. Both locales are served by the same layout
 * file, so React reconciles the existing `<html>` element against the incoming one instead of
 * treating it as a new document — and the incoming tree carries Next.js's injected `<script>`
 * tags, which React refuses to execute on the client and warns about:
 *
 *   Encountered a script tag while rendering React component.
 *
 * The warning is development-only and a production build is clean, so this is not a correctness
 * fix. It is a semantic one: changing language changes the document's `lang`, its font subset and
 * the whole provider tree, which is a new document rather than a navigation within one. Reloading
 * says so plainly, and leaves the console usable for real errors.
 */
export function I18nShell({
  i18nProps,
  children,
}: {
  i18nProps: NonNullable<ComponentProps<typeof RootProvider>['i18n']>;
  children: ReactNode;
}) {
  return (
    <RootProvider
      i18n={{
        ...i18nProps,
        onLocaleChange: (next) => {
          const { pathname, search, hash } = window.location;
          const segments = pathname.split('/');

          // segments[0] is empty because the path starts with a slash, so the locale is at [1].
          if (i18n.languages.includes(segments[1] as never)) {
            segments[1] = next;
          } else {
            segments.splice(1, 0, next);
          }

          window.location.href = segments.join('/') + search + hash;
        },
      }}
    >
      {children}
    </RootProvider>
  );
}
