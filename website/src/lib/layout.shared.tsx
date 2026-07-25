import type { BaseLayoutProps } from 'fumadocs-ui/layouts/shared';
import { appName, gitConfig } from './shared';

/**
 * The `i18n` property of BaseLayoutProps is deprecated in fumadocs 16 and must not be set: the
 * config object carries a function, which cannot cross into a Client Component. The language
 * switcher is provided by RootProvider instead.
 */
export function baseOptions(locale: string): BaseLayoutProps {
  return {
    nav: {
      title: appName,
      url: `/${locale}`,
    },
    githubUrl: `https://github.com/${gitConfig.user}/${gitConfig.repo}`,
  };
}