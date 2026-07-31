import { renderMermaidSVG } from 'beautiful-mermaid';

/**
 * Renders a Mermaid diagram to inline SVG at build time.
 *
 * A Server Component on purpose. The official client-side approach ships the `mermaid` runtime —
 * around 2 MB once its parser and layout dependencies are counted — to every reader, and it has to
 * guard against hydration mismatches because Mermaid needs a DOM that does not exist on the server.
 * React 19 turns those mismatches into hard errors rather than recovering from them silently.
 *
 * `renderMermaidSVG` is synchronous and needs no browser, so the SVG is computed during
 * `next build` and the browser receives markup. Nothing is shipped, nothing hydrates, and there is
 * no flash while a diagram is drawn.
 *
 * Colours are passed as CSS variables rather than resolved values, so one build serves both themes:
 * the SVG references the same custom properties the rest of the page does and follows the theme
 * toggle with no JavaScript of its own.
 */
export function Mermaid({ chart }: { chart: string }): React.ReactElement {
  let svg: string;

  try {
    svg = renderMermaidSVG(chart, {
      bg: 'var(--color-fd-background)',
      fg: 'var(--color-fd-foreground)',
      muted: 'var(--color-fd-muted-foreground)',
      border: 'var(--color-fd-border)',
      transparent: true,
      font: 'inherit',
    });
  } catch {
    // A diagram type the renderer does not support must not fail the build. The source is still
    // the most useful thing available, and it is what the reader would copy out anyway.
    return (
      <pre className="fd-codeblock">
        <code>{chart}</code>
      </pre>
    );
  }

  return (
    <div
      className="my-6 flex justify-center overflow-x-auto"
      // The SVG is produced here from the page's own source at build time. It carries no script.
      dangerouslySetInnerHTML={{ __html: svg }}
    />
  );
}
