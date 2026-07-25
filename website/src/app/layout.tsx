import './global.css';

/**
 * Locale-agnostic shell. Everything that depends on the language, including the html lang
 * attribute and the UI translations, lives in the [lang] layout so a page can never render with
 * the wrong locale attached.
 */
export default function RootLayout({ children }: LayoutProps<'/'>) {
  return children;
}