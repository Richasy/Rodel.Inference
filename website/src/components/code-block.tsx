'use client';

import { useRef, useState, type ComponentProps } from 'react';
import { Check, Copy } from 'lucide-react';

type CodeBlockProps = ComponentProps<'pre'> & {
  icon?: unknown;
  title?: string;
};

export function CodeBlock({
  children,
  className,
  icon: _icon,
  title,
  ...props
}: CodeBlockProps) {
  const preRef = useRef<HTMLPreElement>(null);
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    const text = preRef.current?.textContent ?? '';
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard may be unavailable in restricted contexts.
    }
  }

  return (
    <div className="code-block-wrap">
      {title ? <div className="code-block-title">{title}</div> : null}
      <pre ref={preRef} className={className} {...props}>
        {children}
      </pre>
      <button
        type="button"
        className="code-copy-button"
        onClick={handleCopy}
        aria-label={copied ? 'Copied' : 'Copy code'}
        title={copied ? 'Copied' : 'Copy code'}
      >
        {copied ? <Check size={14} /> : <Copy size={14} />}
      </button>
    </div>
  );
}
