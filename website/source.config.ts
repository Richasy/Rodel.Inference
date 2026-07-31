import { defineConfig, defineDocs } from 'fumadocs-mdx/config';
import { metaSchema, pageSchema } from 'fumadocs-core/source/schema';
import { remarkMdxMermaid } from 'fumadocs-core/mdx-plugins';

// You can customize Zod schemas for frontmatter and `meta.json` here
// see https://fumadocs.dev/docs/mdx/collections
export const docs = defineDocs({
  dir: 'content/docs',
  docs: {
    schema: pageSchema,
    postprocess: {
      includeProcessedMarkdown: true,
    },
  },
  meta: {
    schema: metaSchema,
  },
});

export default defineConfig({
  mdxOptions: {
    // Passed uncalled: a unified plugin *is* the options-taking factory, so `remarkMdxMermaid()`
    // hands remark the transformer, which it then invokes with the options object in place of the
    // tree. The failure is 'Cannot use in operator to search for children in undefined', once per
    // page, and it names neither this file nor the plugin.
    remarkPlugins: [remarkMdxMermaid],
  },
});
