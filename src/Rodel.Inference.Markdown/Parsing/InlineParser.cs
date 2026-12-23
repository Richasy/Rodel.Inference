// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Buffers;

namespace Rodel.Inference.Markdown;

/// <summary>
/// The pure-managed inline-level Markdown parser. It turns a leaf block's raw text into a sequence of inline runs
/// (<see cref="MarkdownInline"/>), resolving backslash escapes, code spans, links, images, autolinks, hard/soft breaks,
/// and emphasis / strong / strikethrough. Emphasis uses the CommonMark delimiter-stack approach (a linked list of
/// delimiter runs paired closer-to-opener with the flanking rules and <c>openers_bottom</c> tracking), so common
/// nesting like <c>**a *b* c**</c> parses cleanly in linear time.
/// </summary>
/// <remarks>
/// Numeric character references and the <b>complete</b> HTML5 named-entity set are decoded (an unrecognized reference
/// is emitted literally — the CommonMark fallback). Backslash escapes, GFM strikethrough, and flanking rules ARE
/// applied. Recursive nesting (nested links/images and nested emphasis) is bounded by <see cref="MaxInlineDepth"/>
/// with literal fallback so adversarial or malformed input never overflows the stack or rescans quadratically.
/// </remarks>
internal static class InlineParser
{
    /// <summary>
    /// Maximum inline AST nesting depth (links + emphasis combined) before excess constructs stay literal text.
    /// </summary>
    internal const int MaxInlineDepth = 64;

    private static readonly SearchValues<char>[] PlainTextTriggers = BuildPlainTextTriggers();

    public static IReadOnlyList<MarkdownInline> Parse(string text, ParseContext context)
    {
        IReadOnlyList<MarkdownInline> inlines = ParseRaw(text, context, 0).Inlines;

        // The smart-punctuation pass runs once on a block's TOP-LEVEL inline list, so a link / image label (parsed via
        // a nested ParseRaw below) is never rewritten — the whole link subtree is opaque to the typographer (fork: an
        // autolink's visible text is a URL, so v1 leaves every link label literal).
        if (context.Options.Typographer)
        {
            inlines = Typographer.Apply(inlines, context.Options.Quotes);
        }

        if (context.Abbreviations && context.AbbreviationDefinitions.Count > 0)
        {
            inlines = AbbreviationPass.Apply(inlines, context.AbbreviationDefinitions);
        }

        return inlines;
    }

    private static (List<MarkdownInline> Inlines, int MaxDepth) ParseRaw(string text, ParseContext context, int depth)
    {
        if (text.Length == 0)
        {
            return ([], 0);
        }

        if (depth >= MaxInlineDepth || IsPlainText(text, context))
        {
            return ([MarkdownInline.TextRun(text)], 0);
        }

        var maxDepth = MaxInlineDepth - depth;
        (var head, var firstDelim, var cappedOrders) = Tokenize(text, context, depth, maxDepth);
        ProcessEmphasis(firstDelim, maxDepth, cappedOrders);
        var folded = Fold(head, null, out var foldedDepth);
        return (folded, foldedDepth);
    }

    private static SearchValues<char>[] BuildPlainTextTriggers()
    {
        var table = new SearchValues<char>[8];
        for (var mask = 0; mask < 8; mask++)
        {
            var chars = "\\&`<[\n*_";
            if ((mask & 1) != 0)
            {
                chars += "~@";
            }

            if ((mask & 2) != 0)
            {
                chars += "$";
            }

            if ((mask & 4) != 0)
            {
                chars += "~^+=";
            }

            table[mask] = SearchValues.Create(chars);
        }

        return table;
    }

    private static bool IsPlainText(string text, ParseContext context)
    {
        var mask = (context.Gfm ? 1 : 0) | (context.Math ? 2 : 0) | (context.ExtendedInline ? 4 : 0);
        var span = text.AsSpan();
        if (span.IndexOfAny(PlainTextTriggers[mask]) >= 0)
        {
            return false;
        }

        if (context.Gfm && (span.IndexOf("://", StringComparison.Ordinal) >= 0
            || span.IndexOf("www.", StringComparison.OrdinalIgnoreCase) >= 0))
        {
            return false;
        }

        return true;
    }

    // A node of the inline working list: a literal-text run, a finished inline (code/link/image/break/emphasis), or a
    // not-yet-resolved emphasis delimiter run. Delimiters are additionally threaded on their own linked list.
    private sealed class Seg
    {
        public Seg? Prev;
        public Seg? Next;
        public int Order;
        public int Depth;
        public bool IsDelim;
        public char DelimChar;
        public int DelimCount;
        public bool CanOpen;
        public bool CanClose;
        public string Text = string.Empty;
        public MarkdownInline? Inline;
        public Seg? PrevDelim;
        public Seg? NextDelim;
    }

    private sealed class InlineScanState
    {
        public Dictionary<int, int>? BracketMap;
        public int BracketMapStart = int.MaxValue;
        public ulong FailedBacktickMask;
        public HashSet<int>? FailedLargeBacktickLengths;
        public bool NoClosingAngle;
        public byte HtmlEofMask;
        public byte FailedTitleAtEofMask;
        public bool NoMoreDollar;

        public bool IsBacktickLengthFailed(int fence) =>
            fence < 64
                ? (FailedBacktickMask & (1UL << fence)) != 0
                : FailedLargeBacktickLengths is not null && FailedLargeBacktickLengths.Contains(fence);

        public void MarkBacktickLengthFailed(int fence)
        {
            if (fence < 64)
            {
                FailedBacktickMask |= 1UL << fence;
            }
            else
            {
                (FailedLargeBacktickLengths ??= []).Add(fence);
            }
        }
    }

    // ---- Tokenize -----------------------------------------------------------------------------------------------

    private static (Seg? Head, Seg? FirstDelim, List<int>? CappedOrders) Tokenize(
        string text,
        ParseContext context,
        int depth,
        int maxDepth)
    {
        Seg? head = null;
        Seg? tail = null;
        Seg? firstDelim = null;
        Seg? lastDelim = null;
        List<int>? cappedOrders = null;
        var scan = new InlineScanState();
        var pending = new System.Text.StringBuilder();
        var nextOrder = 0;
        var i = 0;

        void FlushText()
        {
            if (pending.Length > 0)
            {
                Append(ref head, ref tail, new Seg { Order = nextOrder++, Text = pending.ToString() });
                pending.Clear();
            }
        }

        void AppendInline(MarkdownInline inline, int inlineDepth = 0)
        {
            FlushText();
            var seg = new Seg { Order = nextOrder++, Depth = inlineDepth, Inline = inline };
            Append(ref head, ref tail, seg);
            if (inlineDepth >= maxDepth)
            {
                InsertSorted(ref cappedOrders, seg.Order);
            }
        }

        while (i < text.Length)
        {
            var c = text[i];

            if (c == '\\' && i + 1 < text.Length)
            {
                var n = text[i + 1];
                if (n == '\n')
                {
                    FlushText();
                    AppendInline(MarkdownInline.Break(hard: true));
                    i += 2;
                    continue;
                }

                if (IsAsciiPunctuation(n))
                {
                    pending.Append(n);
                    i += 2;
                    continue;
                }

                pending.Append('\\');
                i++;
                continue;
            }

            if (c == '&' && TryReadEntity(text, i, out var entityValue, out var afterEntity))
            {
                pending.Append(entityValue);
                i = afterEntity;
                continue;
            }

            if (c == '`')
            {
                if (TryReadCodeSpan(text, i, scan, out var code, out var next, out var fenceLength))
                {
                    AppendInline(MarkdownInline.Code(code));
                    i = next;
                    continue;
                }

                // CommonMark §6.1: an unmatched backtick string is emitted literally as a whole run.
                pending.Append(text, i, fenceLength);
                i += fenceLength;
                continue;
            }

            // Inline math ($…$) behind the math extension. The dollarmath / markdown-it-katex flanking rules guard
            // currency ("$5 and $6"): the open '$' is not followed by whitespace, the close '$' is not preceded by
            // whitespace nor followed by a digit, and a '$$' is display math (the block parser's). A '\$' was already
            // turned into a literal '$' by the backslash-punctuation branch above, so an escaped dollar never reaches
            // here. With no inline-math extension registered the renderer degrades the node to its literal source.
            if (c == '$' && context.Math && !scan.NoMoreDollar
                && TryReadInlineMath(text, i, scan, out var latex, out var afterMath))
            {
                AppendInline(MarkdownInline.InlineMath(latex));
                i = afterMath;
                continue;
            }

            if (c == '<' && !scan.NoClosingAngle)
            {
                if (TryReadAutolink(text, i, scan, out var autolink, out var afterAuto))
                {
                    AppendInline(autolink);
                    i = afterAuto;
                    continue;
                }

                if (!scan.NoClosingAngle)
                {
                    var htmlLength = HtmlScanner.MatchInlineHtml(text, i, ref scan.HtmlEofMask);
                    if (htmlLength > 0)
                    {
                        AppendInline(MarkdownInline.RawHtml(text.Substring(i, htmlLength)));
                        i += htmlLength;
                        continue;
                    }
                }
            }

            // GFM extended URL autolink (www. / http:// / https:// / ftp://) at a boundary, written without <>.
            if (context.Gfm
                && (c is 'w' or 'W' or 'h' or 'H' or 'f' or 'F')
                && GfmAutolink.IsBoundary(i == 0 ? '\0' : text[i - 1])
                && GfmAutolink.TryMatchUrl(text, i, out var urlLength, out var urlHref))
            {
                var display = text.Substring(i, urlLength);
                AppendInline(MarkdownInline.LinkTo(urlHref, null, [MarkdownInline.TextRun(display)]), inlineDepth: 1);
                i += urlLength;
                continue;
            }

            // GFM extended email autolink (local@domain) written without <>; the local part is already in `pending`.
            if (context.Gfm && c == '@' && GfmAutolink.TryMatchEmail(text, i, out var emailFrom, out var emailTo)
                && TryRetractPending(pending, text, emailFrom, i))
            {
                var display = text[emailFrom..emailTo];
                AppendInline(MarkdownInline.LinkTo("mailto:" + display, null, [MarkdownInline.TextRun(display)]), inlineDepth: 1);
                i = emailTo;
                continue;
            }

            if (c == '!' && i + 1 < text.Length && text[i + 1] == '['
                && TryReadLink(text, i + 1, isImage: true, context, depth, scan, out var image, out var imageDepth, out var afterImage))
            {
                AppendInline(image, imageDepth);
                i = afterImage;
                continue;
            }

            if (c == '[' && i + 1 < text.Length && text[i + 1] == '^'
                && TryReadFootnoteReference(text, i, context, out var footnote, out var afterFootnote))
            {
                AppendInline(footnote);
                i = afterFootnote;
                continue;
            }

            if (c == '[' && TryReadLink(text, i, isImage: false, context, depth, scan, out var link, out var linkDepth, out var afterLink))
            {
                AppendInline(link, linkDepth);
                i = afterLink;
                continue;
            }

            if (c == '\n')
            {
                // Two or more trailing spaces (or the backslash form above) make a hard break; otherwise a soft one.
                var trailing = 0;
                while (pending.Length - trailing > 0 && pending[pending.Length - 1 - trailing] == ' ')
                {
                    trailing++;
                }

                if (trailing > 0)
                {
                    pending.Length -= trailing;
                }

                FlushText();
                AppendInline(MarkdownInline.Break(hard: trailing >= 2 || context.Breaks));
                i++;
                continue;
            }

            // Subscript ~x~ / superscript ^x^ (markdown-it-sub/sup): a single-delimiter RAW span — one run, no nested
            // markup, no unescaped whitespace, escaped spaces allowed. A single '~' is subscript; a '~~' run falls
            // through to the strikethrough delimiter below, so the two never collide. Opt-in via ExtendedInline.
            if (context.ExtendedInline && (c == '~' || c == '^') && (c != '~' || i + 1 >= text.Length || text[i + 1] != '~')
                && TryReadSubSup(text, i, c, out var subContent, out var afterSub))
            {
                AppendInline(
                    MarkdownInline.Group(
                        c == '~' ? MarkdownInlineKind.Subscript : MarkdownInlineKind.Superscript,
                        [MarkdownInline.TextRun(subContent)]),
                    inlineDepth: 1);
                i = afterSub;
                continue;
            }

            if (c is '*' or '_' || (c == '~' && context.Gfm) || ((c == '+' || c == '=') && context.ExtendedInline))
            {
                FlushText();
                var runStart = i;
                while (i < text.Length && text[i] == c)
                {
                    i++;
                }

                var count = i - runStart;
                var before = runStart > 0 ? text[runStart - 1] : ' ';
                var after = i < text.Length ? text[i] : ' ';
                (var canOpen, var canClose) = Flanking(c, before, after);
                var delim = new Seg
                {
                    Order = nextOrder++,
                    IsDelim = true,
                    DelimChar = c,
                    DelimCount = count,
                    CanOpen = canOpen,
                    CanClose = canClose,
                    Text = new string(c, count),
                };
                Append(ref head, ref tail, delim);
                LinkDelim(ref firstDelim, ref lastDelim, delim);
                continue;
            }

            pending.Append(c);
            i++;
        }

        FlushText();
        return (head, firstDelim, cappedOrders);
    }

    private static void Append(ref Seg? head, ref Seg? tail, Seg seg)
    {
        if (head is null)
        {
            head = tail = seg;
            return;
        }

        seg.Prev = tail;
        tail!.Next = seg;
        tail = seg;
    }

    private static void LinkDelim(ref Seg? first, ref Seg? last, Seg delim)
    {
        if (first is null)
        {
            first = last = delim;
            return;
        }

        delim.PrevDelim = last;
        last!.NextDelim = delim;
        last = delim;
    }

    // ---- Emphasis -----------------------------------------------------------------------------------------------

    private static void ProcessEmphasis(Seg? firstDelim, int maxDepth, List<int>? cappedOrders)
    {
        Span<int> openersBottom = [-1, -1, -1, -1, -1];
        var closer = firstDelim;
        while (closer is not null)
        {
            if (!closer.CanClose || closer.DelimCount == 0)
            {
                closer = closer.NextDelim;
                continue;
            }

            var pairMark = closer.DelimChar is '~' or '+' or '=';
            if (pairMark && closer.DelimCount < 2)
            {
                var next = closer.NextDelim;
                if (!closer.CanOpen)
                {
                    RemoveDelim(closer);
                }

                closer = next;
                continue;
            }

            var bucket = DelimBucket(closer.DelimChar);
            var opener = FindOpener(closer, openersBottom[bucket]);
            if (opener is null)
            {
                openersBottom[bucket] = Math.Max(openersBottom[bucket], closer.Order - 1);
                var next = closer.NextDelim;
                if (!closer.CanOpen)
                {
                    RemoveDelim(closer);
                }

                closer = next;
                continue;
            }

            if (maxDepth <= 0 || HasOrderBetween(cappedOrders, opener.Order, closer.Order))
            {
                openersBottom[bucket] = Math.Max(openersBottom[bucket], opener.Order);
                var next = closer.NextDelim;
                if (!closer.CanOpen)
                {
                    RemoveDelim(closer);
                }

                closer = next;
                continue;
            }

            // Strong / ins / mark / strike consume two delimiters; emphasis consumes one.
            var use = pairMark ? 2 : (opener.DelimCount >= 2 && closer.DelimCount >= 2 ? 2 : 1);
            var kind = closer.DelimChar switch
            {
                '~' => MarkdownInlineKind.Strikethrough,
                '+' => MarkdownInlineKind.Insertion,
                '=' => MarkdownInlineKind.Highlight,
                _ => use == 2 ? MarkdownInlineKind.Strong : MarkdownInlineKind.Emphasis,
            };

            var wrappedOrder = opener.Next is not null && opener.Next != closer ? opener.Next.Order : opener.Order;
            var inner = Fold(opener.Next, closer, out var innerMaxDepth);
            var wrappedDepth = innerMaxDepth + 1;
            var wrapped = new Seg
            {
                Order = wrappedOrder,
                Depth = wrappedDepth,
                Inline = MarkdownInline.Group(kind, inner),
            };
            if (wrappedDepth >= maxDepth)
            {
                InsertSorted(ref cappedOrders, wrappedOrder);
            }

            // Splice the wrapped inline in place of everything strictly between the opener and closer.
            opener.Next = wrapped;
            wrapped.Prev = opener;
            wrapped.Next = closer;
            closer.Prev = wrapped;

            // The delimiters between opener and closer are gone (folded into the inner text); unlink them.
            UnlinkDelimitersBetween(opener, closer);

            opener.DelimCount -= use;
            closer.DelimCount -= use;

            if (opener.DelimCount == 0)
            {
                RemoveSeg(opener);
                RemoveDelim(opener);
            }
            else
            {
                opener.Text = opener.Text[use..];
            }

            if (closer.DelimCount == 0)
            {
                var next = closer.NextDelim;
                RemoveSeg(closer);
                RemoveDelim(closer);
                closer = next;
            }
            else
            {
                closer.Text = closer.Text[..closer.DelimCount];
            }
        }
    }

    private static int DelimBucket(char c) => c switch
    {
        '*' => 0,
        '_' => 1,
        '~' => 2,
        '+' => 3,
        _ => 4,
    };

    private static void InsertSorted(ref List<int>? orders, int order)
    {
        orders ??= [];
        var idx = orders.BinarySearch(order);
        if (idx < 0)
        {
            orders.Insert(~idx, order);
        }
    }

    private static bool HasOrderBetween(List<int>? orders, int openerOrder, int closerOrder)
    {
        if (orders is null || orders.Count == 0)
        {
            return false;
        }

        var idx = orders.BinarySearch(openerOrder + 1);
        if (idx < 0)
        {
            idx = ~idx;
        }

        return idx < orders.Count && orders[idx] < closerOrder;
    }

    private static Seg? FindOpener(Seg closer, int bottomOrder)
    {
        var opener = closer.PrevDelim;
        while (opener is not null && opener.Order > bottomOrder)
        {
            if (opener.CanOpen && opener.DelimChar == closer.DelimChar && opener.DelimCount > 0
                && !(closer.DelimChar is '~' or '+' or '=' && (opener.DelimCount < 2 || closer.DelimCount < 2)))
            {
                return opener;
            }

            opener = opener.PrevDelim;
        }

        return null;
    }

    private static void UnlinkDelimitersBetween(Seg opener, Seg closer)
    {
        var d = opener.NextDelim;
        while (d is not null && d != closer)
        {
            var next = d.NextDelim;
            RemoveDelim(d);
            d = next;
        }
    }

    private static void RemoveSeg(Seg seg)
    {
        seg.Prev?.Next = seg.Next;

        seg.Next?.Prev = seg.Prev;
    }

    private static void RemoveDelim(Seg delim)
    {
        delim.PrevDelim?.NextDelim = delim.NextDelim;

        delim.NextDelim?.PrevDelim = delim.PrevDelim;

        delim.PrevDelim = null;
        delim.NextDelim = null;
    }

    // ---- Fold ---------------------------------------------------------------------------------------------------

    // Builds the inline list from the seg chain [first, stop): text segs and leftover delimiter segs become Text runs
    // (merging adjacent text), finished inline segs pass through.
    private static List<MarkdownInline> Fold(Seg? first, Seg? stop, out int maxDepth)
    {
        List<MarkdownInline> result = [];
        var run = new System.Text.StringBuilder();
        maxDepth = 0;

        void FlushRun()
        {
            if (run.Length > 0)
            {
                result.Add(MarkdownInline.TextRun(run.ToString()));
                run.Clear();
            }
        }

        for (var seg = first; seg is not null && seg != stop; seg = seg.Next)
        {
            if (seg.Inline is { } inline)
            {
                FlushRun();
                result.Add(inline);
                if (seg.Depth > maxDepth)
                {
                    maxDepth = seg.Depth;
                }
            }
            else
            {
                run.Append(seg.Text);
            }
        }

        FlushRun();
        return result;
    }

    // ---- Tokens -------------------------------------------------------------------------------------------------

    private static bool TryReadCodeSpan(
        string text,
        int start,
        InlineScanState scan,
        out string code,
        out int next,
        out int fenceLength)
    {
        code = string.Empty;
        next = start;
        var fence = 0;
        var i = start;
        while (i < text.Length && text[i] == '`')
        {
            fence++;
            i++;
        }

        fenceLength = fence;
        if (scan.IsBacktickLengthFailed(fence))
        {
            return false;
        }

        var contentStart = i;
        while (i < text.Length)
        {
            if (text[i] == '`')
            {
                var runStart = i;
                while (i < text.Length && text[i] == '`')
                {
                    i++;
                }

                if (i - runStart == fence)
                {
                    var content = text[contentStart..runStart].Replace('\n', ' ');

                    // CommonMark: if the content has a non-space and both ends are a space, strip one space each side.
                    if (content.Length >= 2 && content[0] == ' ' && content[^1] == ' '
                        && content.AsSpan().Trim().Length > 0)
                    {
                        content = content[1..^1];
                    }

                    code = content;
                    next = i;
                    return true;
                }
            }
            else
            {
                i++;
            }
        }

        scan.MarkBacktickLengthFailed(fence);
        return false;
    }

    // Reads an inline math span $…$ starting at the opening '$' (`start`), behind the math extension. The
    // dollarmath / markdown-it-katex flanking rules: the open '$' is not followed by whitespace, the close '$'
    // (the first unescaped, single '$') is not preceded by whitespace and not followed by an ASCII digit, the content
    // is non-empty and single-line, and '$$' is display math (declined here). Returns the raw LaTeX (with any inner
    // '\$' kept verbatim) and the index past the closing '$'.
    private static bool TryReadInlineMath(string text, int start, InlineScanState scan, out string latex, out int next)
    {
        latex = string.Empty;
        next = start;

        // '$$' opens display math, handled by the block parser, not an inline span.
        if (start + 1 >= text.Length || text[start + 1] == '$')
        {
            return false;
        }

        // Open delimiter: the char after '$' must not be whitespace.
        var afterOpen = text[start + 1];
        if (afterOpen is ' ' or '\t' or '\n' or '\r')
        {
            return false;
        }

        for (var j = start + 1; j < text.Length; j++)
        {
            var c = text[j];
            if (c == '\\')
            {
                // Skip an escaped char inside the math (e.g. \$ or \alpha\, ) so it cannot close the span.
                j++;
                continue;
            }

            if (c is '\n' or '\r')
            {
                // Inline math is single-line.
                return false;
            }

            if (c != '$')
            {
                continue;
            }

            // A candidate close at j. A '$$' here is display, not an inline close.
            if (j + 1 < text.Length && text[j + 1] == '$')
            {
                return false;
            }

            // Close delimiter: not preceded by whitespace, not followed by an ASCII digit (guards "$5").
            var beforeClose = text[j - 1];
            if (beforeClose is ' ' or '\t')
            {
                return false;
            }

            if (j + 1 < text.Length && char.IsAsciiDigit(text[j + 1]))
            {
                return false;
            }

            var content = text[(start + 1)..j];
            if (content.Length == 0)
            {
                return false;
            }

            latex = content;
            next = j + 1;
            return true;
        }

        scan.NoMoreDollar = true;
        return false;
    }

    // markdown-it-sub/sup: a single-delimiter raw span (~x~ / ^x^). Scans to the next RAW delimiter; the content is one
    // text run with no nested markup and no UNESCAPED whitespace (a '\ ' escaped space is kept). Fails on an empty,
    // whitespace, or unterminated span so the source falls through to literal text.
    private static bool TryReadSubSup(string text, int start, char delim, out string content, out int next)
    {
        content = string.Empty;
        next = start;
        var sb = new System.Text.StringBuilder();
        var i = start + 1;
        var closed = false;
        while (i < text.Length)
        {
            var c = text[i];
            if (c == '\\' && i + 1 < text.Length)
            {
                sb.Append(text[i + 1]);
                i += 2;
                continue;
            }

            if (c == delim)
            {
                closed = true;
                break;
            }

            if (char.IsWhiteSpace(c))
            {
                return false;
            }

            sb.Append(c);
            i++;
        }

        if (!closed || sb.Length == 0)
        {
            return false;
        }

        content = sb.ToString();
        next = i + 1;
        return true;
    }

    // The email local part [from, at) was already appended to `pending`; removes it so the email autolink can be emitted.
    // Returns false (declining the autolink) when `pending` does not end with exactly that local part — an inline
    // construct (an entity, a code span) intervened, so the '@' is not a bare email after all.
    private static bool TryRetractPending(System.Text.StringBuilder pending, string text, int from, int at)
    {
        var length = at - from;
        if (length <= 0 || pending.Length < length)
        {
            return false;
        }

        for (var k = 0; k < length; k++)
        {
            if (pending[pending.Length - length + k] != text[from + k])
            {
                return false;
            }
        }

        pending.Length -= length;
        return true;
    }

    // Reads a GFM footnote reference "[^label]" when a matching definition exists, assigning its first-use number.
    private static bool TryReadFootnoteReference(string text, int start, ParseContext context, out MarkdownInline footnote, out int next)
    {
        footnote = null!;
        next = start;
        if (!context.Gfm)
        {
            return false;
        }

        var labelStart = start + 2; // skip "[^"
        var j = labelStart;
        while (j < text.Length && text[j] != ']' && !char.IsWhiteSpace(text[j]))
        {
            j++;
        }

        if (j == labelStart || j >= text.Length || text[j] != ']')
        {
            return false;
        }

        var label = text[labelStart..j];
        var number = context.Footnotes.Reference(LinkReferenceDefinitions.NormalizeLabel(label));
        if (number == 0)
        {
            return false; // no matching definition: leave "[^label]" as literal text.
        }

        footnote = MarkdownInline.Footnote(label, number);
        next = j + 1;
        return true;
    }

    private static bool TryReadAutolink(string text, int start, InlineScanState scan, out MarkdownInline autolink, out int next)
    {
        autolink = null!;
        next = start;
        var close = -1;
        for (var i = start + 1; i < text.Length; i++)
        {
            var c = text[i];
            if (c == '>')
            {
                close = i;
                break;
            }

            if (c is '<' or ' ' or '\t' or '\n' or '\r')
            {
                return false;
            }
        }

        if (close < 0)
        {
            scan.NoClosingAngle = true;
            return false;
        }

        var inner = text[(start + 1)..close];
        if (inner.Length == 0)
        {
            return false;
        }

        var isUri = IsAbsoluteUri(inner);
        var isEmail = !isUri && IsEmail(inner);
        if (!isUri && !isEmail)
        {
            return false;
        }

        var destination = isEmail ? "mailto:" + inner : inner;
        autolink = MarkdownInline.LinkTo(destination, null, [MarkdownInline.TextRun(inner)]);
        next = close + 1;
        return true;
    }

    private static bool TryReadLink(
        string text,
        int start,
        bool isImage,
        ParseContext context,
        int depth,
        InlineScanState scan,
        out MarkdownInline link,
        out int inlineDepth,
        out int next)
    {
        link = null!;
        inlineDepth = 0;
        next = start;

        // start points at '['. The link text may contain balanced brackets (e.g. an image inside a link), so the close
        // is found by bracket depth, skipping code spans and escapes.
        var textEnd = FindClosingBracket(text, start, scan);
        if (textEnd < 0)
        {
            return false;
        }

        var after = textEnd + 1;

        // Inline link: [text](dest "title")
        if (after < text.Length && text[after] == '(')
        {
            var j = after + 1;
            MarkdownLinkSyntax.Spnl(text, ref j);
            var destination = string.Empty;
            if (j < text.Length && text[j] != ')' && !MarkdownLinkSyntax.TryParseDestination(text, ref j, out destination))
            {
                return false;
            }

            MarkdownLinkSyntax.Spnl(text, ref j);

            // Optional image size suffix: ![alt](url =WxH) / =Wx / =xH (the markdown-it-imsize / CommunityToolkit-Labs
            // convention). Recognized only for an image, only after the destination, and only when it parses as a
            // strict [digits]x[digits] with at least one dimension followed by a boundary; otherwise nothing is
            // consumed and the '=' falls to the ')' check below (which fails the link, leaving the source literal —
            // the same as before this feature existed).
            int? imageWidth = null;
            int? imageHeight = null;
            if (isImage && TryParseImageSize(text, ref j, out imageWidth, out imageHeight))
            {
                MarkdownLinkSyntax.Spnl(text, ref j);
            }

            string? title = null;
            if (j < text.Length && text[j] is '"' or '\'' or '(')
            {
                var quoteBit = TitleQuoteBit(text[j]);
                if ((scan.FailedTitleAtEofMask & quoteBit) != 0)
                {
                    return false;
                }

                if (!MarkdownLinkSyntax.TryParseTitle(text, ref j, out var parsedTitle, out var reachedEof))
                {
                    if (reachedEof)
                    {
                        scan.FailedTitleAtEofMask |= quoteBit;
                    }

                    return false;
                }

                title = parsedTitle;
                MarkdownLinkSyntax.Spnl(text, ref j);
            }

            if (j >= text.Length || text[j] != ')')
            {
                return false;
            }

            var inlineLabel = text[(start + 1)..textEnd];
            (link, inlineDepth) = MakeLink(isImage, destination, title, inlineLabel, context, depth, imageWidth, imageHeight);
            next = j + 1;
            return true;
        }

        if (context.ReferenceScope is null && context.Definitions.Count == 0)
        {
            return false;
        }

        if (depth >= MaxInlineDepth)
        {
            return false;
        }

        // Reference link: full [text][ref], collapsed [text][], or shortcut [text]. Enforce CommonMark's
        // 999-character link-label limit and reject unescaped brackets before copying or normalizing so
        // deeply nested brackets never allocate quadratically or retain unbounded unresolved keys.
        ReadOnlySpan<char> refSpan;
        int refEnd;
        if (after < text.Length && text[after] == '[')
        {
            if (after + 1 < text.Length && text[after + 1] == ']')
            {
                refSpan = text.AsSpan(start + 1, textEnd - start - 1);
                if (!MarkdownLinkSyntax.IsValidLinkLabel(refSpan))
                {
                    return false;
                }

                refEnd = after + 2;
            }
            else if (MarkdownLinkSyntax.TryParseLabel(text, after, out var inner, out var afterRef))
            {
                refSpan = inner.AsSpan();
                refEnd = afterRef;
            }
            else
            {
                return false;
            }
        }
        else
        {
            refSpan = text.AsSpan(start + 1, textEnd - start - 1);
            if (!MarkdownLinkSyntax.IsValidLinkLabel(refSpan))
            {
                return false;
            }

            refEnd = after;
        }

        if (context.Definitions.Count == 0
            && context.ReferenceScope is { CanTrackMoreUnresolved: false })
        {
            return false;
        }

        var normalizedRef = LinkReferenceDefinitions.NormalizeLabel(refSpan);
        if (context.Definitions.TryGetValue(normalizedRef, out var def))
        {
            context.ReferenceScope?.ResolvedKeys.Add(normalizedRef);
            var label = text[(start + 1)..textEnd];
            (link, inlineDepth) = MakeLink(isImage, def.Destination, def.Title, label, context, depth, null, null);
            next = refEnd;
            return true;
        }

        if (context.ReferenceScope is not null && normalizedRef.Length > 0)
        {
            _ = context.ReferenceScope.TryTrackUnresolved(normalizedRef);
        }

        return false;
    }

    private static byte TitleQuoteBit(char open) => open switch
    {
        '"' => 1,
        '\'' => 2,
        _ => 4,
    };

    private static (MarkdownInline Inline, int InlineDepth) MakeLink(
        bool isImage,
        string destination,
        string? title,
        string label,
        ParseContext context,
        int depth,
        int? width,
        int? height)
    {
        (var children, var childDepth) = ParseRaw(label, context, depth + 1);
        return isImage
            ? (MarkdownInline.ImageTo(destination, title, PlainText(children), width, height), 0)
            : (MarkdownInline.LinkTo(destination, title, children), childDepth + 1);
    }

    // Parses an optional image size suffix `=WxH` / `=Wx` / `=xH` at text[j] (which must be '='). On success it sets
    // width/height (in epx; either may be null when that dimension is omitted), advances j past the suffix, and
    // returns true; it requires at least one dimension and a boundary char after the size (whitespace, the closing
    // ')', or a title quote), else it consumes nothing and returns false (the markdown-it-imsize convention).
    private static bool TryParseImageSize(string text, ref int j, out int? width, out int? height)
    {
        width = null;
        height = null;
        if (j >= text.Length || text[j] != '=')
        {
            return false;
        }

        var k = j + 1;
        var w = ReadDimension(text, ref k);
        if (k >= text.Length || (text[k] != 'x' && text[k] != 'X'))
        {
            return false;
        }

        k++;
        var h = ReadDimension(text, ref k);
        if (w is null && h is null)
        {
            return false;
        }

        // The size must be a whole token: the next char ends it (whitespace, the closing ')', or a title-quote start).
        if (k < text.Length && text[k] is not (' ' or '\t' or '\n' or '\r' or ')' or '"' or '\'' or '('))
        {
            return false;
        }

        width = w;
        height = h;
        j = k;
        return true;
    }

    // Reads a run of ASCII digits into a positive dimension, advancing k; null when there is no digit or the run
    // overflows an int (an absurd value is simply ignored for that axis).
    private static int? ReadDimension(string text, ref int k)
    {
        var start = k;
        while (k < text.Length && text[k] is >= '0' and <= '9')
        {
            k++;
        }

        return k > start && int.TryParse(text.AsSpan(start, k - start), out var value) ? value : null;
    }

    // Finds the bracket closing a link text run: balanced (a nested '[' raises the depth), skipping escapes and code
    // spans so a ']' inside backticks or an escaped ']' does not close it. Falls back once to an O(N) stack map on
    // nested or unclosed brackets so adversarial "[[[...[[[" never rescans quadratically.
    private static int FindClosingBracket(string text, int openBracketIndex, InlineScanState scan)
    {
        if (openBracketIndex >= scan.BracketMapStart)
        {
            return scan.BracketMap!.TryGetValue(openBracketIndex, out var cachedClose) ? cachedClose : -1;
        }

        var i = openBracketIndex + 1;
        var fastLimit = Math.Min(text.Length, openBracketIndex + 65);
        while (i < fastLimit)
        {
            var c = text[i];
            if (c == '\\')
            {
                i += 2;
                continue;
            }

            if (c == '`')
            {
                if (TryReadCodeSpan(text, i, scan, out _, out var afterCode, out var failedFence))
                {
                    i = afterCode;
                }
                else
                {
                    i += failedFence;
                }

                continue;
            }

            if (c == '[')
            {
                break;
            }

            if (c == ']')
            {
                return i;
            }

            i++;
        }

        scan.BracketMap = BuildBracketMap(text, openBracketIndex, scan);
        scan.BracketMapStart = openBracketIndex;
        return scan.BracketMap.TryGetValue(openBracketIndex, out var closeIndex) ? closeIndex : -1;
    }

    private static Dictionary<int, int> BuildBracketMap(string text, int fromIndex, InlineScanState scan)
    {
        var map = new Dictionary<int, int>();
        var stack = new Stack<int>();
        var i = fromIndex;
        while (i < text.Length)
        {
            var c = text[i];
            if (c == '\\')
            {
                i += 2;
                continue;
            }

            if (c == '`')
            {
                if (TryReadCodeSpan(text, i, scan, out _, out var afterCode, out var failedFence))
                {
                    i = afterCode;
                }
                else
                {
                    i += failedFence;
                }

                continue;
            }

            if (c == '[')
            {
                stack.Push(i);
            }
            else if (c == ']' && stack.Count > 0)
            {
                map[stack.Pop()] = i;
            }

            i++;
        }

        return map;
    }

    // The plain text of an inline run (formatting stripped) — the CommonMark image alt rule.
    private static string PlainText(IReadOnlyList<MarkdownInline> inlines)
    {
        var sb = new System.Text.StringBuilder();
        AppendPlain(inlines, sb);
        return sb.ToString();
    }

    private static void AppendPlain(IReadOnlyList<MarkdownInline> inlines, System.Text.StringBuilder sb)
    {
        foreach (var inline in inlines)
        {
            switch (inline.Kind)
            {
                case MarkdownInlineKind.Text:
                case MarkdownInlineKind.CodeSpan:
                case MarkdownInlineKind.Image:
                case MarkdownInlineKind.InlineMath:
                    sb.Append(inline.Text);
                    break;
                case MarkdownInlineKind.SoftBreak:
                case MarkdownInlineKind.HardBreak:
                    sb.Append('\n');
                    break;
                default:
                    AppendPlain(inline.Children, sb);
                    break;
            }
        }
    }

    // ---- Helpers ------------------------------------------------------------------------------------------------

    private static (bool CanOpen, bool CanClose) Flanking(char delimChar, char before, char after)
    {
        var afterWhitespace = char.IsWhiteSpace(after);
        var afterPunctuation = IsAsciiPunctuation(after);
        var beforeWhitespace = char.IsWhiteSpace(before);
        var beforePunctuation = IsAsciiPunctuation(before);

        var leftFlanking = !afterWhitespace && (!afterPunctuation || beforeWhitespace || beforePunctuation);
        var rightFlanking = !beforeWhitespace && (!beforePunctuation || afterWhitespace || afterPunctuation);

        if (delimChar == '_')
        {
            // Intraword underscores do not start/end emphasis.
            return (leftFlanking && (!rightFlanking || beforePunctuation), rightFlanking && (!leftFlanking || afterPunctuation));
        }

        return (leftFlanking, rightFlanking);
    }

    // Reads an HTML entity / numeric character reference at `&` (start). Numeric forms (&#1234; decimal, &#x1F600; /
    // &#X1F600; hex) decode to the Unicode scalar (0, out-of-range or a surrogate -> U+FFFD, per CommonMark); a named
    // reference decodes against the complete HTML5 set. An unrecognized reference returns false and is emitted literally
    // (the CommonMark fallback). Internal so the shared link-syntax decoder reuses it.
    internal static bool TryReadEntity(string text, int start, out string value, out int next)
    {
        value = string.Empty;
        next = start;
        var remaining = text.Length - (start + 1);
        if (remaining <= 0)
        {
            return false;
        }

        var rel = text.AsSpan(start + 1, Math.Min(remaining, 32)).IndexOf(';');
        if (rel <= 0)
        {
            return false;
        }

        var semicolon = start + 1 + rel;
        var body = text.AsSpan(start + 1, rel);

        if (body[0] == '#')
        {
            var hex = body.Length > 1 && (body[1] == 'x' || body[1] == 'X');
            var digits = hex ? body[2..] : body[1..];
            if (digits.Length is 0 or > 7)
            {
                return false;
            }

            if (!uint.TryParse(digits, hex ? System.Globalization.NumberStyles.HexNumber : System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out var code))
            {
                return false;
            }

            value = code is 0 or > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF) ? "\uFFFD" : char.ConvertFromUtf32((int)code);
            next = semicolon + 1;
            return true;
        }

        foreach (var ch in body)
        {
            if (!char.IsAsciiLetterOrDigit(ch))
            {
                return false;
            }
        }

        if (!HtmlEntities.TryGet(text.Substring(start + 1, rel), out var named))
        {
            return false;
        }

        value = named;
        next = semicolon + 1;
        return true;
    }

    internal static bool IsAsciiPunctuation(char c) =>
        c is (>= '!' and <= '/') or (>= ':' and <= '@') or (>= '[' and <= '`') or (>= '{' and <= '~');

    private static bool IsAbsoluteUri(string s)
    {
        var colon = s.IndexOf(':', StringComparison.Ordinal);
        if (colon < 2)
        {
            return false;
        }

        if (!char.IsAsciiLetter(s[0]))
        {
            return false;
        }

        for (var i = 1; i < colon; i++)
        {
            if (!char.IsAsciiLetterOrDigit(s[i]) && s[i] is not ('+' or '.' or '-'))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsEmail(string s)
    {
        var at = s.IndexOf('@', StringComparison.Ordinal);
        return at > 0 && at < s.Length - 1 && s.IndexOf('@', at + 1) < 0 && s.Contains('.', StringComparison.Ordinal);
    }
}
