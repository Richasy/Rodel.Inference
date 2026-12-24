import { defineI18n } from 'fumadocs-core/i18n';

/**
 * English is the default language at `/`, matching the repository convention that every
 * committed artifact is written in English. Simplified Chinese is served as a peer under `/zh`.
 */
export const i18n = defineI18n({
  defaultLanguage: 'en',
  languages: ['en', 'zh'],
  hideLocale: 'default-locale',
});
