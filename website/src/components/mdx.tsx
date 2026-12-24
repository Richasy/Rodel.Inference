import type { MDXComponents } from 'mdx/types';
import Link from 'next/link';
import type { ComponentProps, ReactNode } from 'react';
import {
  ArrowUpRight,
  CircleAlert,
  Info,
  Lightbulb,
  ShieldAlert,
  TriangleAlert,
} from 'lucide-react';
import { CodeBlock } from './code-block';

type CalloutKind = 'info' | 'note' | 'tip' | 'warn' | 'warning' | 'important' | 'caution';

/**
 * Ensures internal page links carry a canonical trailing slash matching `trailingSlash: true`
 * static export paths, while leaving external URLs, anchors, and file links untouched.
 */
function normalizeInternalHref(href: string): string {
  if (!href.startsWith('/') || href.startsWith('//')) return href;
  const hashIndex = href.indexOf('#');
  const queryIndex = href.indexOf('?');
  const splitIndex =
    hashIndex >= 0 && queryIndex >= 0
      ? Math.min(hashIndex, queryIndex)
      : Math.max(hashIndex, queryIndex);
  const pathname = splitIndex >= 0 ? href.slice(0, splitIndex) : href;
  const suffix = splitIndex >= 0 ? href.slice(splitIndex) : '';
  if (pathname === '/' || pathname.endsWith('/') || /\.[a-z0-9]+$/i.test(pathname)) {
    return href;
  }
  return `${pathname}/${suffix}`;
}

function MdxAnchor({ href, children, ...props }: ComponentProps<'a'>) {
  if (!href) return <a {...props}>{children}</a>;
  if (href.startsWith('/') && !href.startsWith('//') && !/\.[a-z0-9]+$/i.test(href.split(/[?#]/)[0])) {
    return (
      <Link href={normalizeInternalHref(href)} {...props}>
        {children}
      </Link>
    );
  }
  return (
    <a href={href} {...props}>
      {children}
    </a>
  );
}

function normalizeCalloutType(type?: string): 'note' | 'tip' | 'warning' | 'important' | 'caution' {
  switch (type) {
    case 'warn':
    case 'warning':
      return 'warning';
    case 'tip':
      return 'tip';
    case 'important':
      return 'important';
    case 'caution':
    case 'error':
      return 'caution';
    case 'info':
    case 'note':
    default:
      return 'note';
  }
}

function Callout({
  children,
  title,
  type = 'info',
}: {
  children: ReactNode;
  title?: string;
  type?: CalloutKind | string;
}) {
  const kind = normalizeCalloutType(type);
  const Icon = {
    note: Info,
    tip: Lightbulb,
    important: CircleAlert,
    warning: TriangleAlert,
    caution: ShieldAlert,
  }[kind];

  return (
    <aside className={`callout ${kind}`}>
      <span className="callout-mark" aria-hidden="true">
        <Icon size={18} strokeWidth={1.8} />
      </span>
      <div>
        {title ? <strong>{title}</strong> : null}
        <div>{children}</div>
      </div>
    </aside>
  );
}

function Cards({ children }: { children: ReactNode }) {
  return <div className="guide-grid">{children}</div>;
}

function Card({
  href,
  title,
  description,
  children,
}: {
  href?: string;
  title: string;
  description?: string;
  children?: ReactNode;
}) {
  const body = (
    <>
      <strong>
        <span>{title}</span>
        {href ? <ArrowUpRight size={15} className="guide-card-arrow" /> : null}
      </strong>
      {description ? <p className="guide-card-description">{description}</p> : null}
      {children ? <div className="guide-card-description">{children}</div> : null}
    </>
  );

  if (!href) {
    return <div className="guide-card static-card">{body}</div>;
  }

  if (href.startsWith('http://') || href.startsWith('https://')) {
    return (
      <a className="guide-card" href={href} target="_blank" rel="noreferrer">
        {body}
      </a>
    );
  }

  return (
    <Link className="guide-card" href={normalizeInternalHref(href)}>
      {body}
    </Link>
  );
}

export function getMDXComponents(components?: MDXComponents) {
  return {
    a: MdxAnchor,
    Callout,
    Cards,
    Card,
    pre: CodeBlock,
    ...components,
  } satisfies MDXComponents;
}

export const useMDXComponents = getMDXComponents;

declare global {
  type MDXProvidedComponents = ReturnType<typeof getMDXComponents>;
}
