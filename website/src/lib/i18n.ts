import { defineI18n } from 'fumadocs-core/i18n';

/**
 * English is the default language, matching the repository convention that every committed
 * artifact is written in English. Chinese is a first-class translation rather than an
 * afterthought: the primary maintainer works in Chinese, and Hugging Face being impractical in
 * China is one of the reasons ModelScope is a peer registry.
 */
export const i18n = defineI18n({
  defaultLanguage: 'en',
  languages: ['en', 'zh'],
});
