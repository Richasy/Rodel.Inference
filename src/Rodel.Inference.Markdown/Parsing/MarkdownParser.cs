// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;

namespace Rodel.Inference.Markdown;

/// <summary>
/// The pure-managed block-level Markdown parser. It turns the source into the document AST by a recursive
/// line-based scan: each container block (the document, a block quote, a list item) parses a list of lines that have
/// had its own prefix stripped, so nesting (a list inside a block quote, a nested list) falls out of recursing on the
/// dedented child lines. Leaf blocks (headings, paragraphs) hand their text to the <see cref="InlineParser"/>.
/// </summary>
/// <remarks>
/// This release covers CommonMark <b>core</b>: ATX + setext headings, paragraphs, thematic breaks, fenced and indented
/// code blocks, block quotes, and bullet / ordered lists (nestable) — enough for the overwhelming majority of real
/// documents. Deliberately deferred (documented in the roadmap ADR, not silently wrong): HTML blocks, lazy continuation
/// lines, and full loose/tight list-spacing detection. The parser never throws on malformed input — anything it does
/// not recognize falls through to a paragraph.
/// </remarks>
internal static class MarkdownParser
{
    /// <summary>
    /// Maximum recursive container nesting depth (block quotes, lists, containers, definition lists)
    /// before remaining nested lines degrade to literal paragraphs.
    /// </summary>
    internal const int MaxBlockDepth = 64;

    public static MarkdownDocument Parse(string source, MarkdownParseOptions options) =>
        ParseCore(source, new ParseContext(options));

    internal static MarkdownDocument ParseBlock(
        string source,
        MarkdownParseOptions options,
        MarkdownReferenceScope referenceScope,
        List<DefinedLinkReference> newlyDefinedReferences) =>
        ParseCore(source, new ParseContext(options, referenceScope, newlyDefinedReferences));

    private static MarkdownDocument ParseCore(string source, ParseContext context)
    {
        // Normalize line endings and fuse line splitting with byte-offset indexing in one scan.
        var normalized = NormalizeLineEndings(source);
        (var lines, var lineStarts) = SplitLinesWithStarts(normalized);

        // Two-pass: the block pass collects link reference + footnote definitions, the inline pass resolves references.
        var root = new MarkdownBlock(MarkdownBlockKind.Document) { Span = new SourceSpan(0, normalized.Length) };
        foreach (var block in ParseBlocks(lines, context, 0, lineStarts, normalized.Length))
        {
            root.Add(block);
        }

        ParseInlinesIn(root, context);
        AppendFootnoteSection(root, context);
        AssignHeadingSlugs(root, context);
        var hasDocumentGlobalDependencies =
            context.Definitions.Count > 0 ||
            context.Footnotes.HasSyntax ||
            context.AbbreviationDefinitions.Count > 0;
        return new MarkdownDocument(normalized, root, hasDocumentGlobalDependencies);
    }

    internal static string NormalizeLineEndings(string source)
    {
        var firstCr = source.IndexOf('\r');
        if (firstCr < 0)
        {
            return source;
        }

        var builder = new System.Text.StringBuilder(source.Length);
        builder.Append(source, 0, firstCr);
        for (var i = firstCr; i < source.Length; i++)
        {
            var c = source[i];
            if (c == '\r')
            {
                if (i + 1 < source.Length && source[i + 1] == '\n')
                {
                    i++;
                }

                builder.Append('\n');
            }
            else
            {
                builder.Append(c);
            }
        }

        return builder.ToString();
    }

    private static (List<string> Lines, List<int> LineStarts) SplitLinesWithStarts(string normalized)
    {
        var lines = new List<string>();
        var lineStarts = new List<int>();
        var span = normalized.AsSpan();
        var start = 0;

        while (true)
        {
            lineStarts.Add(start);
            var rel = span[start..].IndexOf('\n');
            if (rel < 0)
            {
                lines.Add(start == 0 ? normalized : normalized[start..]);
                break;
            }

            lines.Add(normalized.Substring(start, rel));
            start += rel + 1;
        }

        return (lines, lineStarts);
    }

    // Assigns each heading a deduplicated GitHub-style slug (foo / foo-1 / foo-2) in document order when anchors are on.
    // Off (the default) -> headings carry no slug, byte-for-byte unchanged. Done after the inline pass so the heading's
    // plain text is final; the slug strips markup, so emphasis/code in a heading still yields a clean slug.
    private static void AssignHeadingSlugs(MarkdownBlock root, ParseContext context)
    {
        if (!context.HeadingAnchors)
        {
            return;
        }

        var allocator = new SlugAllocator();
        AssignHeadingSlugs(root, allocator);
    }

    private static void AssignHeadingSlugs(MarkdownBlock block, SlugAllocator allocator)
    {
        if (block.Kind == MarkdownBlockKind.Heading)
        {
            block.HeadingSlug = allocator.Allocate(InlinePlainText(block.Inlines));
        }

        foreach (var child in block.Children)
        {
            AssignHeadingSlugs(child, allocator);
        }
    }

    // Parses a flat list of (already prefix-stripped) lines into a sequence of sibling blocks.
    private static List<MarkdownBlock> ParseBlocks(
        List<string> lines,
        ParseContext context,
        int depth,
        IReadOnlyList<int>? lineStarts,
        int sourceLength)
    {
        if (depth >= MaxBlockDepth)
        {
            return ParseLiteralFallbackBlocks(lines, lineStarts, sourceLength);
        }

        List<MarkdownBlock> blocks = [];
        var i = 0;
        while (i < lines.Count)
        {
            var line = lines[i];
            if (IsBlank(line))
            {
                i++;
                continue;
            }

            var startLine = i;

            // A footnote definition ("[^label]: content") is collected for the bottom section and contributes no block.
            if (TryParseFootnoteDefinition(lines, ref i, context))
            {
                continue;
            }

            // An abbreviation definition ("*[ABBR]: full text") is collected for the inline pass and contributes no
            // block (markdown-it-abbr, opt-in). First definition of a label wins; an empty title is not a definition.
            if (context.Abbreviations && TryParseAbbrDefinition(lines, ref i, context))
            {
                continue;
            }

            if (TryParseFence(lines, ref i, out var fence))
            {
                AddParsedBlock(blocks, fence, startLine, i, lineStarts, sourceLength);
                continue;
            }

            // A generic ::: container (markdown-it-container), opt-in via the registered MarkdownParseOptions.Containers
            // set. Only a `:::name` whose first word is a registered type is claimed; an unregistered / nameless `:::`
            // line falls through to a paragraph (literal), matching markdown-it's "validate claims it" fallback.
            if (context.HasContainers && TryParseContainer(lines, ref i, context, depth, out var container))
            {
                AddParsedBlock(blocks, container, startLine, i, lineStarts, sourceLength);
                continue;
            }

            // A $$...$$ display-math block (opt-in via MarkdownParseOptions.MathExtensions). It becomes a code block with
            // info "math", surfaced exactly like a ```math fence; with
            // no math renderer registered it falls back to a plain code block. A standalone `$$` also interrupts a running
            // paragraph (see ParseParagraph), so it needs no blank line before it.
            if (context.Math && TryParseMathBlock(lines, ref i, out var math))
            {
                AddParsedBlock(blocks, math, startLine, i, lineStarts, sourceLength);
                continue;
            }

            if (TryParseHtmlBlock(lines, ref i, out var html))
            {
                AddParsedBlock(blocks, html, startLine, i, lineStarts, sourceLength);
                continue;
            }

            if (TryParseAtxHeading(line, out var heading))
            {
                i++;
                AddParsedBlock(blocks, heading, startLine, i, lineStarts, sourceLength);
                continue;
            }

            // A `[[toc]]` line on its own expands to a table of contents (markdown-it-table-of-contents), opt-in via
            // MarkdownParseOptions.Toc. It is a leaf the renderer fills from the document's headings; off, `[[toc]]`
            // stays a literal paragraph. It also interrupts a running paragraph (see ParseParagraph).
            if (context.Toc && IsTocLine(line))
            {
                i++;
                AddParsedBlock(
                    blocks,
                    new MarkdownBlock(MarkdownBlockKind.TableOfContents),
                    startLine,
                    i,
                    lineStarts,
                    sourceLength);
                continue;
            }

            if (IsThematicBreak(line))
            {
                i++;
                AddParsedBlock(
                    blocks,
                    new MarkdownBlock(MarkdownBlockKind.ThematicBreak),
                    startLine,
                    i,
                    lineStarts,
                    sourceLength);
                continue;
            }

            if (IsBlockQuote(line))
            {
                var quote = ParseBlockQuote(lines, ref i, context, depth);
                AddParsedBlock(blocks, quote, startLine, i, lineStarts, sourceLength);
                continue;
            }

            if (IsListMarker(line, out _))
            {
                var list = ParseList(lines, ref i, context, depth);
                AddParsedBlock(blocks, list, startLine, i, lineStarts, sourceLength);
                continue;
            }

            if (context.Gfm && TryParseTable(lines, ref i, out var table))
            {
                AddParsedBlock(blocks, table, startLine, i, lineStarts, sourceLength);
                continue;
            }

            // A Pandoc definition list (markdown-it-deflist, opt-in): a term line then a ": def" line. It is below the
            // table check (a header+delimiter pair is a table) and above the paragraph fallback.
            if (context.DefinitionLists && TryParseDefinitionList(lines, ref i, context, depth, out var deflist))
            {
                AddParsedBlock(blocks, deflist, startLine, i, lineStarts, sourceLength);
                continue;
            }

            if (IndentWidth(line) >= 4)
            {
                var code = ParseIndentedCode(lines, ref i);
                AddParsedBlock(blocks, code, startLine, i, lineStarts, sourceLength);
                continue;
            }

            // A paragraph may be nothing but link reference definitions, in which case it contributes no block.
            var paragraph = ParseParagraph(lines, ref i, context);
            if (paragraph is not null)
            {
                AddParsedBlock(blocks, paragraph, startLine, i, lineStarts, sourceLength);
            }
        }

        return blocks;
    }

    private static List<MarkdownBlock> ParseLiteralFallbackBlocks(
        List<string> lines,
        IReadOnlyList<int>? lineStarts,
        int sourceLength)
    {
        List<MarkdownBlock> blocks = [];
        var i = 0;
        while (i < lines.Count)
        {
            if (IsBlank(lines[i]))
            {
                i++;
                continue;
            }

            var startLine = i;
            var firstLine = lines[i];
            List<string>? extraLines = null;
            i++;

            while (i < lines.Count && !IsBlank(lines[i]))
            {
                extraLines ??= [firstLine];
                extraLines.Add(lines[i]);
                i++;
            }

            var text = extraLines is null ? firstLine : string.Join('\n', extraLines);
            var paragraph = new MarkdownBlock(MarkdownBlockKind.Paragraph);
            paragraph.SetInlines([new MarkdownInline(MarkdownInlineKind.Text, text)]);
            AddParsedBlock(blocks, paragraph, startLine, i, lineStarts, sourceLength);
        }

        return blocks;
    }

    private static void AddParsedBlock(
        List<MarkdownBlock> blocks,
        MarkdownBlock block,
        int startLine,
        int endLine,
        IReadOnlyList<int>? lineStarts,
        int sourceLength)
    {
        if (lineStarts is not null)
        {
            var start = lineStarts[Math.Min(startLine, lineStarts.Count - 1)];
            var end = endLine < lineStarts.Count ? lineStarts[endLine] : sourceLength;
            block.Span = new SourceSpan(start, end);
        }

        blocks.Add(block);
    }

    // ---- Leaf blocks --------------------------------------------------------------------------------------------

    private static bool TryParseAtxHeading(string line, out MarkdownBlock heading)
    {
        heading = null!;
        var start = LeadingSpaces(line, 3);
        var hashes = 0;
        var j = start;
        while (j < line.Length && line[j] == '#')
        {
            hashes++;
            j++;
        }

        // 1..6 hashes, then end of line or at least one space (so "#foo" is a paragraph, "# foo" a heading).
        if (hashes is < 1 or > 6 || (j < line.Length && line[j] != ' ' && line[j] != '\t'))
        {
            return false;
        }

        var content = line[j..].Trim();

        // A closing sequence of hashes (optionally space-padded) is stripped: "## H ##" -> "H".
        var end = content.Length;
        while (end > 0 && content[end - 1] == '#')
        {
            end--;
        }

        if (end < content.Length && (end == 0 || content[end - 1] == ' '))
        {
            content = content[..end].TrimEnd();
        }

        heading = new MarkdownBlock(MarkdownBlockKind.Heading) { HeadingLevel = hashes };
        heading.SetInlines([new MarkdownInline(MarkdownInlineKind.Text, content)]);
        return true;
    }

    // A `[[toc]]` placeholder line: only whitespace + `[[toc]]` (case-insensitive), <=3 leading spaces (4 = indented code).
    private static bool IsTocLine(string line)
    {
        if (IndentWidth(line) >= 4)
        {
            return false;
        }

        return line.Trim().Equals("[[toc]]", StringComparison.OrdinalIgnoreCase);
    }

    // The concatenated plain text of inline runs (for slugging a heading); markup nodes contribute their children's text.
    private static string InlinePlainText(IReadOnlyList<MarkdownInline> inlines)
    {
        var builder = new System.Text.StringBuilder();
        AppendPlainText(inlines, builder);
        return builder.ToString();
    }

    private static void AppendPlainText(IReadOnlyList<MarkdownInline> inlines, System.Text.StringBuilder builder)
    {
        foreach (var inline in inlines)
        {
            if (inline.Text is { Length: > 0 } text)
            {
                builder.Append(text);
            }

            AppendPlainText(inline.Children, builder);
        }
    }

    private static MarkdownBlock? ParseParagraph(List<string> lines, ref int i, ParseContext context)
    {
        string? firstLine = null;
        List<string>? extraLines = null;

        while (i < lines.Count)
        {
            var line = lines[i];
            if (IsBlank(line))
            {
                break;
            }

            // A setext underline turns the paragraph collected so far into a heading (CommonMark §4.3). It takes
            // precedence over a thematic break when it follows paragraph text, so it is checked before the interrupt
            // set; a standalone `---` (with no preceding paragraph text) is a thematic break, handled in ParseBlocks.
            if (firstLine is not null && IsSetextUnderline(line, out var level))
            {
                i++;
                var headingText = extraLines is null ? firstLine : string.Join('\n', extraLines);
                var heading = new MarkdownBlock(MarkdownBlockKind.Heading) { HeadingLevel = level };
                heading.SetInlines([new MarkdownInline(MarkdownInlineKind.Text, headingText)]);
                return heading;
            }

            // A GFM table interrupts the paragraph: when the line just collected is a table header and THIS line is its
            // matching delimiter row, the table begins at the header (GFM tables terminate a preceding paragraph even
            // with no blank line between). End the paragraph before the header and let ParseBlocks parse the table from
            // there. The check mirrors TryParseTable, so a non-table delimiter / column mismatch keeps the paragraph.
            if (context.Gfm && firstLine is not null
                && GfmTables.TryParseDelimiterRow(line, out var tableAlignments)
                && GfmTables.SplitCells(extraLines is null ? firstLine : extraLines[^1]).Count == tableAlignments.Count)
            {
                if (extraLines is null)
                {
                    firstLine = null;
                }
                else
                {
                    extraLines.RemoveAt(extraLines.Count - 1);
                    if (extraLines.Count == 1)
                    {
                        firstLine = extraLines[0];
                        extraLines = null;
                    }
                }

                i--;
                break;
            }

            if (IsInterruptingBlockStart(line))
            {
                break;
            }

            // A $$...$$ display-math block interrupts a running paragraph (it terminates the paragraph even with no
            // blank line between, matching the ```math fence and markdown-it-katex's block interruptor). Peek with a
            // copy of the cursor so this only breaks when a REAL math block starts here — an unclosed `$$` is not math,
            // so it stays paragraph text. Opt-in (context.Math) and only mid-paragraph (the first line was already
            // offered to TryParseMathBlock by ParseBlocks).
            if (context.Math && firstLine is not null)
            {
                var peek = i;
                if (TryParseMathBlock(lines, ref peek, out _))
                {
                    break;
                }
            }

            // A registered ::: container opener interrupts a running paragraph (markdown-it-container registers with
            // alt: ['paragraph', ...], so a container terminates a preceding paragraph even with no blank line between).
            // Only a REGISTERED name claims it — an unregistered / nameless ::: stays paragraph text — so the break
            // mirrors TryParseContainer's claim test. IsContainerStart does not mutate i, so we just end the paragraph
            // here and let ParseBlocks parse the container from this line.
            if (context.HasContainers && firstLine is not null
                && IsContainerStart(line, out _, out var containerName, out _)
                && containerName.Length > 0 && context.IsRegisteredContainer(containerName))
            {
                break;
            }

            // A `[[toc]]` line interrupts a running paragraph (terminates it with no blank line between, like the other
            // block interruptors); opt-in and only mid-paragraph (the first line was already offered by ParseBlocks).
            if (context.Toc && firstLine is not null && IsTocLine(line))
            {
                break;
            }

            // Strip only LEADING indentation; trailing spaces are preserved because two of them signal a hard break.
            var trimmed = line.TrimStart();
            if (firstLine is null)
            {
                firstLine = trimmed;
            }
            else
            {
                extraLines ??= [firstLine];
                extraLines.Add(trimmed);
            }

            i++;
        }

        if (firstLine is null)
        {
            return null;
        }

        // A paragraph may begin with link reference definitions; they are peeled (and registered) and the remainder is
        // the paragraph. A paragraph that was nothing but definitions contributes no block (the caller skips a null).
        var raw = extraLines is null ? firstLine : string.Join('\n', extraLines);
        var text = LinkReferenceDefinitions.Extract(raw, context.Definitions, context.NewlyDefinedReferences);
        if (text.Length == 0)
        {
            return null;
        }

        var paragraph = new MarkdownBlock(MarkdownBlockKind.Paragraph);
        paragraph.SetInlines([new MarkdownInline(MarkdownInlineKind.Text, text)]);
        return paragraph;
    }

    // A setext heading underline (CommonMark §4.3): ≤3 leading spaces, then a run of only `=` (level 1) or only `-`
    // (level 2), then only trailing spaces/tabs. It is valid only as the continuation of paragraph text (the caller
    // checks that); `===` is never anything else, while `---` here wins over a thematic break.
    private static bool IsSetextUnderline(string line, out int level)
    {
        level = 0;
        var start = LeadingSpaces(line, 3);
        if (start >= line.Length || (line[start] != '=' && line[start] != '-'))
        {
            return false;
        }

        var c = line[start];
        var j = start;
        while (j < line.Length && line[j] == c)
        {
            j++;
        }

        for (var k = j; k < line.Length; k++)
        {
            if (line[k] != ' ' && line[k] != '\t')
            {
                return false;
            }
        }

        level = c == '=' ? 1 : 2;
        return true;
    }

    // A paragraph is interrupted by a heading, thematic break, fence, block quote, or list marker (the common set).
    private static bool IsInterruptingBlockStart(string line) =>
        TryParseAtxHeading(line, out _)
        || IsThematicBreak(line)
        || MarkdownFence.TryParseStart(line, out _, out _, out _, out _)
        || HtmlScanner.MatchBlockStart(line, interruptingParagraph: true) != 0
        || IsBlockQuote(line)
        || IsInterruptingListMarker(line);

    // A list marker interrupts a paragraph only when it would start a non-empty item, and — for an ordered list — only
    // when it starts at 1 (CommonMark §5.2/§5.3). A blank bullet or "2." never breaks the running paragraph.
    private static bool IsInterruptingListMarker(string line)
    {
        if (!IsListMarker(line, out var marker))
        {
            return false;
        }

        if (marker.Ordered && marker.Number != 1)
        {
            return false;
        }

        return line.Length > marker.ContentIndent && line[marker.ContentIndent..].Trim().Length > 0;
    }

    // ---- GFM tables (extension 4.10) ----------------------------------------------------------------------------

    // A table is a header row immediately followed by a delimiter row (with the same cell count), then zero or more
    // body rows. It is recognized at a block boundary here, and ParseParagraph also yields to a table delimiter that
    // follows a header line, so a table terminates a preceding paragraph even with no blank line. The body ends at a
    // blank line or the start of another block.
    private static bool TryParseTable(List<string> lines, ref int i, out MarkdownBlock table)
    {
        table = null!;
        if (i + 1 >= lines.Count)
        {
            return false;
        }

        // A header indented 4+ columns is an indented code block, not a table (the indented-code dispatch runs after
        // the table dispatch, so the guard lives here).
        if (IndentWidth(lines[i]) >= 4)
        {
            return false;
        }

        if (!GfmTables.TryParseDelimiterRow(lines[i + 1], out var alignments))
        {
            return false;
        }

        var headerCells = GfmTables.SplitCells(lines[i]);
        if (headerCells.Count != alignments.Count)
        {
            return false;
        }

        var node = new MarkdownBlock(MarkdownBlockKind.Table);
        node.Add(BuildTableRow(headerCells, alignments, isHeader: true));
        i += 2;

        while (i < lines.Count && !IsBlank(lines[i]) && !IsInterruptingBlockStart(lines[i]))
        {
            var cells = GfmTables.SplitCells(lines[i]);
            node.Add(BuildTableRow(cells, alignments, isHeader: false));
            i++;
        }

        table = node;
        return true;
    }

    private static MarkdownBlock BuildTableRow(List<string> cells, List<MarkdownTableAlignment> alignments, bool isHeader)
    {
        var row = new MarkdownBlock(MarkdownBlockKind.TableRow) { IsTableHeader = isHeader };
        var count = Math.Min(cells.Count, alignments.Count);
        for (var c = 0; c < count; c++)
        {
            var cell = new MarkdownBlock(MarkdownBlockKind.TableCell)
            {
                Alignment = alignments[c],
                IsTableHeader = isHeader,
            };

            if (cells[c].Length > 0)
            {
                cell.SetInlines([MarkdownInline.TextRun(cells[c])]);
            }

            row.Add(cell);
        }

        return row;
    }

    // ---- Raw HTML blocks (CommonMark 4.6) -----------------------------------------------------------------------

    // Recognizes a raw HTML block so it does not corrupt the surrounding parse; its lines are carried verbatim. Types
    // 1..5 end on a line meeting their close condition (that line included); types 6 and 7 end at a blank line (not
    // included) or end of input. The self-drawn renderer shows the literal source; HTML is never rendered as markup.
    private static bool TryParseHtmlBlock(List<string> lines, ref int i, out MarkdownBlock block)
    {
        block = null!;
        var type = HtmlScanner.MatchBlockStart(lines[i], interruptingParagraph: false);
        if (type == 0)
        {
            return false;
        }

        List<string> content = [];
        while (i < lines.Count)
        {
            var line = lines[i];
            if (type is 6 or 7 && IsBlank(line))
            {
                break;
            }

            content.Add(line);
            i++;
            if (type <= 5 && HtmlScanner.ClosesBlock(type, line))
            {
                break;
            }
        }

        block = new MarkdownBlock(MarkdownBlockKind.HtmlBlock) { Literal = string.Join("\n", content) };
        return true;
    }

    // ---- Code blocks --------------------------------------------------------------------------------------------
    private static bool TryParseFence(List<string> lines, ref int i, out MarkdownBlock code)
    {
        code = null!;
        if (!MarkdownFence.TryParseStart(lines[i], out var fenceChar, out var fenceLength, out var infoSpan, out var fenceIndent))
        {
            return false;
        }

        var info = infoSpan.IsEmpty ? null : infoSpan.ToString();
        i++;
        List<string> content = [];
        while (i < lines.Count)
        {
            var line = lines[i];
            if (MarkdownFence.IsClose(line, fenceChar, fenceLength))
            {
                i++;
                break;
            }

            // An indented opening fence removes up to that many leading spaces from each content line (CommonMark §4.5).
            content.Add(fenceIndent > 0 ? StripColumns(line, fenceIndent) : line);
            i++;
        }

        code = new MarkdownBlock(MarkdownBlockKind.CodeBlock)
        {
            Info = info,
            Literal = string.Join("\n", content),
        };
        return true;
    }

    // ---- Generic ::: container (markdown-it-container) ----------------------------------------------------------------
    // Opt-in (a registered MarkdownParseOptions.Containers name): a `::: name [title]` ... `:::` block whose body is full
    // recursive block Markdown. The opener is >=3 colons (<=3 leading spaces; 4 = indented code); the first word after the
    // colons is the type name and the rest of the line (trimmed) is an optional custom title (the VitePress arg rule). A
    // close is a colon-only line with >= the opener's colon count (<=3 indent), so nesting works by giving the outer
    // container MORE colons than the inner — the first colon-only line with enough colons closes, exactly as
    // markdown-it-container documents. An unclosed container auto-closes at the end of the input. Only a registered name
    // is claimed; an unregistered / nameless `:::` line returns false and falls through to a paragraph (literal),
    // matching markdown-it's default `validate` fallback.
    private static bool TryParseContainer(List<string> lines, ref int i, ParseContext context, int depth, out MarkdownBlock container)
    {
        container = null!;
        if (!IsContainerStart(lines[i], out var openCount, out var name, out var title))
        {
            return false;
        }

        if (name.Length == 0 || !context.IsRegisteredContainer(name))
        {
            return false; // Unregistered / colon-only line: not claimed, let it be literal (paragraph).
        }

        var start = i + 1;
        var j = start;
        while (j < lines.Count && !IsContainerClose(lines[j], openCount))
        {
            j++;
        }

        var body = lines.GetRange(start, j - start);

        // Consume the close fence line when one was found; an unclosed container ends at the input end (auto-close).
        i = j < lines.Count ? j + 1 : j;

        container = new MarkdownBlock(MarkdownBlockKind.Container)
        {
            ContainerName = name,
            ContainerTitle = title,
        };
        foreach (var block in ParseBlocks(body, context, depth + 1, null, 0))
        {
            container.Add(block);
        }

        return true;
    }

    // An opening (or colon-only) `:::` line. Returns its colon run length (>=3), the registered type name (the first word
    // after the colons, or empty for a colon-only line), and the optional custom title (the trimmed remainder, or null).
    private static bool IsContainerStart(string line, out int markerCount, out string name, out string? title)
    {
        markerCount = 0;
        name = string.Empty;
        title = null;

        var start = LeadingSpaces(line, 3);
        var j = start;
        while (j < line.Length && line[j] == ':')
        {
            j++;
        }

        markerCount = j - start;
        if (markerCount < 3)
        {
            return false;
        }

        var param = line[j..].Trim();
        if (param.Length == 0)
        {
            return true; // Colon-only line — a potential close, never a claimable open (empty name).
        }

        var space = param.IndexOf(' ', StringComparison.Ordinal);
        if (space < 0)
        {
            name = param;
        }
        else
        {
            name = param[..space];
            var rest = param[(space + 1)..].Trim();
            title = rest.Length == 0 ? null : rest;
        }

        return true;
    }

    // A container close: a colon-only line (after <=3 leading spaces, only spaces trailing) whose colon run is at least
    // the opener's count.
    private static bool IsContainerClose(string line, int openCount)
    {
        var start = LeadingSpaces(line, 3);
        var j = start;
        while (j < line.Length && line[j] == ':')
        {
            j++;
        }

        return j - start >= openCount && line[j..].Trim().Length == 0;
    }

    // ---- Display math ($$...$$) ---------------------------------------------------------------------------------------
    // Opt-in (MarkdownParseOptions.MathExtensions): a `$$` display-math block (the Pandoc / markdown-it-katex / GitHub
    // display form). It is surfaced as a CodeBlock with info "math" so the existing extension dispatch (RenderCodeBlock)
    // hands it to the math renderer with no renderer-side change, identical to a ```math fence. Single-line `$$ x $$` and
    // multi-line `$$ \n ... \n $$` are both recognized; an unclosed `$$` is NOT a math block (it falls to a paragraph, so
    // a stray `$$` never swallows the rest of the document).
    private static bool TryParseMathBlock(List<string> lines, ref int i, out MarkdownBlock block)
    {
        block = null!;
        var first = lines[i];
        var start = LeadingSpaces(first, 3);
        if (start + 1 >= first.Length || first[start] != '$' || first[start + 1] != '$')
        {
            return false;
        }

        var remainder = first[(start + 2)..];

        // Single-line `$$ ... $$`: a closing `$$` later on the same line.
        var close = remainder.IndexOf("$$", StringComparison.Ordinal);
        if (close >= 0)
        {
            var singleInner = remainder[..close].Trim();
            if (singleInner.Length == 0)
            {
                return false; // `$$$$` / `$$ $$` — empty, not math.
            }

            i++;
            block = MathBlock(singleInner);
            return true;
        }

        // Multi-line: collect lines until one ending with `$$`.
        List<string> content = [];
        if (remainder.Trim().Length > 0)
        {
            content.Add(remainder);
        }

        var j = i + 1;
        var closed = false;
        while (j < lines.Count)
        {
            var trimmed = lines[j].TrimEnd();
            if (trimmed.EndsWith("$$", StringComparison.Ordinal))
            {
                var beforeClose = trimmed[..^2];
                if (beforeClose.Trim().Length > 0)
                {
                    content.Add(beforeClose);
                }

                j++;
                closed = true;
                break;
            }

            content.Add(lines[j]);
            j++;
        }

        if (!closed)
        {
            return false; // Unclosed `$$` — let the line be a paragraph instead of eating the document.
        }

        i = j;
        block = MathBlock(string.Join("\n", content).Trim());
        return true;
    }

    private static MarkdownBlock MathBlock(string latex) =>
        new(MarkdownBlockKind.CodeBlock) { Info = "math", Literal = latex };

    private static MarkdownBlock ParseIndentedCode(List<string> lines, ref int i)
    {
        List<string> content = [];
        var lastNonBlank = -1;
        while (i < lines.Count)
        {
            var line = lines[i];
            if (IsBlank(line))
            {
                content.Add(string.Empty);
                i++;
                continue;
            }

            if (IndentWidth(line) < 4)
            {
                break;
            }

            content.Add(StripColumns(line, 4));
            lastNonBlank = content.Count - 1;
            i++;
        }

        // Trim trailing blank lines that were swept in while looking ahead.
        if (lastNonBlank >= 0 && lastNonBlank + 1 < content.Count)
        {
            content.RemoveRange(lastNonBlank + 1, content.Count - lastNonBlank - 1);
        }

        return new MarkdownBlock(MarkdownBlockKind.CodeBlock) { Literal = string.Join("\n", content) };
    }

    // ---- Block quotes -------------------------------------------------------------------------------------------

    private static MarkdownBlock ParseBlockQuote(List<string> lines, ref int i, ParseContext context, int depth)
    {
        List<string> inner = [];
        while (i < lines.Count && IsBlockQuote(lines[i]))
        {
            inner.Add(StripBlockQuoteMarker(lines[i]));
            i++;
        }

        var quote = new MarkdownBlock(MarkdownBlockKind.BlockQuote);

        // GitHub alert (GFM): a block quote whose first line is exactly a [!TYPE] marker becomes a callout — the marker
        // line is dropped and the rest is the alert body. A non-alert quote (no marker / unknown type / inline text
        // after the marker) keeps every line and renders as a plain block quote.
        var bodyStart = 0;
        if (context.Gfm && inner.Count > 0 && AlertMarker.TryParse(inner[0], out var severity))
        {
            quote.Alert = severity;
            bodyStart = 1;
        }

        var body = bodyStart == 0 ? inner : inner.GetRange(1, inner.Count - 1);
        foreach (var block in ParseBlocks(body, context, depth + 1, null, 0))
        {
            quote.Add(block);
        }

        return quote;
    }

    private static bool IsBlockQuote(string line)
    {
        var start = LeadingSpaces(line, 3);
        return start < line.Length && line[start] == '>';
    }

    private static string StripBlockQuoteMarker(string line)
    {
        var start = LeadingSpaces(line, 3);
        var j = start + 1; // the '>'
        if (j < line.Length && line[j] == ' ')
        {
            j++; // one optional space after the marker
        }

        return line[j..];
    }

    // ---- Lists --------------------------------------------------------------------------------------------------

    private static MarkdownBlock ParseList(List<string> lines, ref int i, ParseContext context, int depth)
    {
        _ = IsListMarker(lines[i], out var first);
        var list = new MarkdownBlock(MarkdownBlockKind.List)
        {
            Ordered = first.Ordered,
            ListStart = first.Number,
        };

        var loose = false;
        while (i < lines.Count && IsListMarker(lines[i], out var marker) && marker.Ordered == first.Ordered)
        {
            list.Add(ParseListItem(lines, ref i, marker, context, depth, out var interiorBlank, out var trailingBlank));

            // The list is loose if an item holds a blank-separated block (interiorBlank), or a blank line separates this
            // item from the next (trailingBlank + a following item of the same kind — CommonMark §5.3).
            loose = loose || interiorBlank
                || (trailingBlank && i < lines.Count && IsListMarker(lines[i], out var nextMarker) && nextMarker.Ordered == first.Ordered);
        }

        list.IsLoose = loose;
        return list;
    }

    private static MarkdownBlock ParseListItem(List<string> lines, ref int i, ListMarker marker, ParseContext context, int depth, out bool interiorBlank, out bool trailingBlank)
    {
        // The item's content column: the marker's indent + its width (bullet/digits + delimiter + following spaces).
        // The FIRST line strips that many leading characters (the marker prefix); continuation lines strip that many
        // columns of indentation (the marker prefix is whitespace there). Recursing on the stripped lines yields
        // nested lists / block quotes / multi-paragraph item content for free.
        var contentIndent = marker.ContentIndent;
        var firstLine = lines[i];
        List<string> itemLines = [firstLine.Length > contentIndent ? firstLine[contentIndent..] : string.Empty];
        i++;

        var lastNonBlank = itemLines[0].Trim().Length == 0 ? -1 : 0;
        while (i < lines.Count)
        {
            var line = lines[i];
            if (IsBlank(line))
            {
                itemLines.Add(string.Empty);
                i++;
                continue;
            }

            // A line dedented below the content column ends this item (the list loop decides if it is the next item).
            if (IndentWidth(line) < contentIndent)
            {
                break;
            }

            itemLines.Add(StripColumns(line, contentIndent));
            lastNonBlank = itemLines.Count - 1;
            i++;
        }

        // A blank line between two content lines means the item holds blank-separated blocks (the intra-item loose
        // signal); blank lines swept in past the last content are trailing (the inter-item signal when another item
        // follows). Both are computed before the trailing blanks are trimmed off.
        trailingBlank = lastNonBlank >= 0 && lastNonBlank + 1 < itemLines.Count;
        interiorBlank = false;
        for (var k = 1; k < lastNonBlank; k++)
        {
            if (itemLines[k].Trim().Length == 0)
            {
                interiorBlank = true;
                break;
            }
        }

        if (trailingBlank)
        {
            itemLines.RemoveRange(lastNonBlank + 1, itemLines.Count - lastNonBlank - 1);
        }

        var item = new MarkdownBlock(MarkdownBlockKind.ListItem);
        foreach (var block in ParseBlocks(itemLines, context, depth + 2, null, 0))
        {
            item.Add(block);
        }

        if (context.Gfm)
        {
            ApplyTaskMarker(item);
        }

        return item;
    }

    // Detects a GFM task-list item: a list item whose first block is a paragraph beginning with "[ ]", "[x]" or "[X]"
    // followed by a space (or end of text). The marker is stripped from the paragraph and recorded on the item.
    private static void ApplyTaskMarker(MarkdownBlock item)
    {
        if (item.Children.Count == 0 || item.Children[0].Kind != MarkdownBlockKind.Paragraph)
        {
            return;
        }

        var para = item.Children[0];
        if (para.Inlines.Count != 1)
        {
            return;
        }

        var text = para.Inlines[0].Text ?? string.Empty;
        if (text.Length < 3 || text[0] != '[' || text[2] != ']')
        {
            return;
        }

        var mark = text[1];
        if (mark is not (' ' or 'x' or 'X'))
        {
            return;
        }

        // The marker must be followed by a space/tab, or be the whole content.
        if (text.Length > 3 && text[3] is not (' ' or '\t'))
        {
            return;
        }

        item.IsTaskItem = true;
        item.IsChecked = mark is 'x' or 'X';
        para.SetInlines([MarkdownInline.TextRun(text.Length > 3 ? text[4..] : string.Empty)]);
    }

    private readonly record struct ListMarker(bool Ordered, int Number, int ContentIndent);

    private static bool IsListMarker(string line, out ListMarker marker)
    {
        marker = default;
        var indent = LeadingSpaces(line, 3);
        if (indent >= line.Length)
        {
            return false;
        }

        var c = line[indent];
        if (c is '-' or '+' or '*')
        {
            var after = indent + 1; // the column after the bullet character
            if (after < line.Length && line[after] != ' ' && line[after] != '\t')
            {
                return false; // a bullet needs a following space (else "*foo" is emphasis text)
            }

            var spaces = CountSpaces(line, after);
            marker = new ListMarker(false, 1, after + Math.Min(Math.Max(spaces, 1), 4));
            return true;
        }

        if (char.IsAsciiDigit(c))
        {
            var j = indent;
            while (j < line.Length && char.IsAsciiDigit(line[j]) && j - indent < 9)
            {
                j++;
            }

            if (j >= line.Length || (line[j] != '.' && line[j] != ')'))
            {
                return false;
            }

            var after = j + 1; // the column after the delimiter
            if (after < line.Length && line[after] != ' ' && line[after] != '\t')
            {
                return false;
            }

            var spaces = CountSpaces(line, after);
            var number = int.Parse(line[indent..j], CultureInfo.InvariantCulture);
            marker = new ListMarker(true, number, after + Math.Min(Math.Max(spaces, 1), 4));
            return true;
        }

        return false;
    }

    // ---- Thematic break -----------------------------------------------------------------------------------------

    private static bool IsThematicBreak(string line)
    {
        var start = LeadingSpaces(line, 3);
        if (start >= line.Length)
        {
            return false;
        }

        var c = line[start];
        if (c != '-' && c != '*' && c != '_')
        {
            return false;
        }

        var count = 0;
        for (var j = start; j < line.Length; j++)
        {
            var ch = line[j];
            if (ch == c)
            {
                count++;
            }
            else if (ch != ' ' && ch != '\t')
            {
                return false;
            }
        }

        return count >= 3;
    }

    // ---- Inline pass --------------------------------------------------------------------------------------------

    private static void ParseInlinesIn(MarkdownBlock block, ParseContext context)
    {
        if (block.Kind is MarkdownBlockKind.Heading or MarkdownBlockKind.Paragraph or MarkdownBlockKind.TableCell or MarkdownBlockKind.DefinitionTerm)
        {
            if (block.Inlines.Count == 0)
            {
                return;
            }

            var raw = block.Inlines.Count == 1 ? block.Inlines[0].Text ?? string.Empty : string.Empty;
            block.SetInlines(InlineParser.Parse(raw, context));
            return;
        }

        foreach (var child in block.Children)
        {
            ParseInlinesIn(child, context);
        }
    }

    // ---- Definition lists (Pandoc / markdown-it-deflist) --------------------------------------------------------

    // A definition list: one or more term lines, then one or more ": definition" lines, optionally repeated. Each term
    // is a <dt> (inline), each definition a <dd> (its first-line content + lazily-continued lines, parsed as blocks).
    // Returns false (leaving i untouched) unless the first term is immediately followed by a ": " definition.
    private static bool TryParseDefinitionList(List<string> lines, ref int i, ParseContext context, int depth, out MarkdownBlock list)
    {
        list = null!;
        var j = i;
        var items = new List<MarkdownBlock>();
        while (j < lines.Count)
        {
            // Collect contiguous non-blank term lines (a line that is not itself a definition marker).
            var terms = new List<string>();
            while (j < lines.Count && !IsBlank(lines[j]) && !IsDefMarker(lines[j], out _))
            {
                terms.Add(lines[j].TrimStart());
                j++;
            }

            if (terms.Count == 0 || j >= lines.Count || !IsDefMarker(lines[j], out _))
            {
                break;
            }

            foreach (var term in terms)
            {
                var dt = new MarkdownBlock(MarkdownBlockKind.DefinitionTerm);
                dt.SetInlines([new MarkdownInline(MarkdownInlineKind.Text, term)]);
                items.Add(dt);
            }

            while (j < lines.Count && IsDefMarker(lines[j], out var first))
            {
                var body = new List<string> { first };
                j++;
                while (j < lines.Count && !IsBlank(lines[j]) && !IsDefMarker(lines[j], out _) && IndentWidth(lines[j]) >= 2)
                {
                    body.Add(lines[j].Length >= 2 ? lines[j][2..] : lines[j].TrimStart());
                    j++;
                }

                var dd = new MarkdownBlock(MarkdownBlockKind.DefinitionDetail);
                foreach (var child in ParseBlocks(body, context, depth + 2, null, 0))
                {
                    dd.Add(child);
                }

                items.Add(dd);
            }

            if (j < lines.Count && IsBlank(lines[j]))
            {
                j++;
            }
        }

        if (items.Count == 0)
        {
            return false;
        }

        list = new MarkdownBlock(MarkdownBlockKind.DefinitionList);
        foreach (var item in items)
        {
            list.Add(item);
        }

        i = j;
        return true;
    }

    private static bool IsDefMarker(string line, out string content)
    {
        content = string.Empty;
        var start = LeadingSpaces(line, 3);
        if (start >= line.Length || (line[start] != ':' && line[start] != '~') || start + 1 >= line.Length || line[start + 1] != ' ')
        {
            return false;
        }

        content = line[(start + 2)..].TrimStart();
        return content.Length > 0;
    }

    // ---- Abbreviations (markdown-it-abbr) -----------------------------------------------------------------------

    // A "*[LABEL]: title" definition line — stored for the inline pass, first definition wins, contributes no block.
    private static bool TryParseAbbrDefinition(List<string> lines, ref int i, ParseContext context)
    {
        var line = lines[i];
        var s = LeadingSpaces(line, 3);
        if (s + 1 >= line.Length || line[s] != '*' || line[s + 1] != '[')
        {
            return false;
        }

        var close = line.IndexOf(']', s + 2);
        if (close < 0 || close + 1 >= line.Length || line[close + 1] != ':')
        {
            return false;
        }

        var label = line[(s + 2)..close].Trim();
        var title = line[(close + 2)..].Trim();
        if (label.Length == 0 || title.Length == 0)
        {
            return false;
        }

        if (!context.AbbreviationDefinitions.ContainsKey(label))
        {
            context.AbbreviationDefinitions[label] = title;
        }

        i++;
        return true;
    }

    // ---- Footnotes (GitHub footnotes extension) -----------------------------------------------------------------
    // Recognizes a footnote definition "[^label]: content", collecting its content (the rest of the line plus indented
    // continuation lines) into the footnote context. It contributes no block at its position; defined-and-referenced
    // footnotes are rendered in a section at the document end (AppendFootnoteSection).
    private static bool TryParseFootnoteDefinition(List<string> lines, ref int i, ParseContext context)
    {
        if (!context.Gfm)
        {
            return false;
        }

        var line = lines[i];
        if (!TryReadFootnoteLabel(line, out var label, out var afterColon))
        {
            return false;
        }

        // The first content line is the remainder after "[^label]:" (leading spaces trimmed).
        var firstContent = line[afterColon..].TrimStart(' ', '\t');
        List<string> content = [firstContent];
        i++;

        // Continuation lines: a blank line, or a line indented at least four columns (the definition's content column),
        // belongs to the footnote. A non-indented non-blank line ends it.
        while (i < lines.Count)
        {
            if (IsBlank(lines[i]))
            {
                // A blank may be interior (followed by more indented content) or the end; peek the next non-blank.
                var j = i;
                while (j < lines.Count && IsBlank(lines[j]))
                {
                    j++;
                }

                if (j < lines.Count && IndentWidth(lines[j]) >= 4)
                {
                    while (i < j)
                    {
                        content.Add(string.Empty);
                        i++;
                    }

                    continue;
                }

                break;
            }

            if (IndentWidth(lines[i]) < 4)
            {
                break;
            }

            content.Add(StripColumns(lines[i], 4));
            i++;
        }

        // Trim trailing blank lines.
        while (content.Count > 0 && content[^1].Length == 0)
        {
            content.RemoveAt(content.Count - 1);
        }

        context.Footnotes.Define(LinkReferenceDefinitions.NormalizeLabel(label), content);
        return true;
    }

    // Matches "[^label]:" at the line start (up to 3 leading spaces); the label is non-empty and has no whitespace or ']'.
    private static bool TryReadFootnoteLabel(string line, out string label, out int afterColon)
    {
        label = string.Empty;
        afterColon = 0;
        var i = LeadingSpaces(line, 3);
        if (i + 1 >= line.Length || line[i] != '[' || line[i + 1] != '^')
        {
            return false;
        }

        var start = i + 2;
        var j = start;
        while (j < line.Length && line[j] != ']' && !char.IsWhiteSpace(line[j]))
        {
            j++;
        }

        if (j == start || j >= line.Length || line[j] != ']' || j + 1 >= line.Length || line[j + 1] != ':')
        {
            return false;
        }

        label = line[start..j];
        afterColon = j + 2;
        return true;
    }

    // Builds the bottom footnotes section from the referenced definitions (in first-reference order). Each definition's
    // content lines are parsed as blocks; the numbered FootnoteDefinition wraps them.
    private static void AppendFootnoteSection(MarkdownBlock root, ParseContext context)
    {
        if (!context.Footnotes.HasReferences)
        {
            return;
        }

        var group = new MarkdownBlock(MarkdownBlockKind.FootnoteGroup);

        // A footnote's content may itself reference further footnotes (appended to the order), so iterate by index.
        for (var idx = 0; idx < context.Footnotes.Order.Count; idx++)
        {
            var label = context.Footnotes.Order[idx];
            var definition = new MarkdownBlock(MarkdownBlockKind.FootnoteDefinition) { FootnoteNumber = idx + 1 };
            foreach (var block in ParseBlocks([.. context.Footnotes.ContentOf(label)], context, 1, null, 0))
            {
                ParseInlinesIn(block, context);
                definition.Add(block);
            }

            group.Add(definition);
        }

        root.Add(group);
    }

    // ---- Whitespace helpers -------------------------------------------------------------------------------------

    private static bool IsBlank(string line) => line.AsSpan().Trim().IsEmpty;

    // The index of the first non-leading-space character, but never advancing past `maxColumns` (CommonMark allows up
    // to 3 leading spaces before a block marker; a 4th makes it indented code).
    private static int LeadingSpaces(string line, int maxColumns)
    {
        var i = 0;
        while (i < line.Length && i < maxColumns && line[i] == ' ')
        {
            i++;
        }

        return i;
    }

    private static int CountSpaces(string line, int from)
    {
        var i = from;
        while (i < line.Length && line[i] == ' ')
        {
            i++;
        }

        return i - from;
    }

    // The indentation width of a line in columns (a tab counts as up to the next 4-column tab stop).
    private static int IndentWidth(string line)
    {
        var width = 0;
        foreach (var c in line)
        {
            if (c == ' ')
            {
                width++;
            }
            else if (c == '\t')
            {
                width += 4 - (width % 4);
            }
            else
            {
                break;
            }
        }

        return width;
    }

    // Removes up to `columns` of leading indentation (spaces / tab stops), keeping the remainder of the line.
    private static string StripColumns(string line, int columns)
    {
        var width = 0;
        var i = 0;
        while (i < line.Length && width < columns)
        {
            if (line[i] == ' ')
            {
                width++;
                i++;
            }
            else if (line[i] == '\t')
            {
                width += 4 - (width % 4);
                i++;
            }
            else
            {
                break;
            }
        }

        return line[i..];
    }
}
