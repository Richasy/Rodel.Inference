namespace Rodel.Inference.Markdown;

/// <summary>
/// The pure-managed inline-level Markdown parser. It turns a leaf block's raw text into a sequence of inline runs
/// (<see cref="MarkdownInline"/>), resolving backslash escapes, code spans, links, images, autolinks, hard/soft breaks,
/// and emphasis / strong / strikethrough. Emphasis uses the CommonMark delimiter-stack approach (a linked list of
/// delimiter runs paired closer-to-opener with the flanking rules), so common nesting like <c>**a *b* c**</c> parses
/// correctly. The whole result merges into ONE rich-text widget per block, which is what makes the text selectable.
/// </summary>
/// <remarks>
/// Simplifications documented in the roadmap ADR (not silently wrong): the emphasis "rule of three" and the full
/// openers-bottom optimization are omitted (they affect only pathological inputs). Numeric character references and the
/// <b>complete</b> HTML5 named-entity set are decoded (an unrecognized reference is emitted literally — the CommonMark
/// fallback). Backslash escapes, the GFM strikethrough, and the flanking rules ARE applied. The parser never throws —
/// an unterminated construct falls back to literal text.
/// </remarks>
internal static class InlineParser
{
    public static IReadOnlyList<MarkdownInline> Parse(string text, ParseContext context)
    {
        IReadOnlyList<MarkdownInline> inlines = ParseRaw(text, context);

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

    private static List<MarkdownInline> ParseRaw(string text, ParseContext context)
    {
        (Seg? head, Seg? firstDelim) = Tokenize(text, context);
        ProcessEmphasis(firstDelim);
        return Fold(head, null);
    }

    // A node of the inline working list: a literal-text run, a finished inline (code/link/image/break/emphasis), or a
    // not-yet-resolved emphasis delimiter run. Delimiters are additionally threaded on their own linked list.
    private sealed class Seg
    {
        public Seg? Prev;
        public Seg? Next;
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

    // ---- Tokenize -----------------------------------------------------------------------------------------------

    private static (Seg? Head, Seg? FirstDelim) Tokenize(string text, ParseContext context)
    {
        Seg? head = null;
        Seg? tail = null;
        Seg? firstDelim = null;
        Seg? lastDelim = null;
        var pending = new System.Text.StringBuilder();
        var i = 0;

        void FlushText()
        {
            if (pending.Length > 0)
            {
                Append(ref head, ref tail, new Seg { Text = pending.ToString() });
                pending.Clear();
            }
        }

        void AppendInline(MarkdownInline inline)
        {
            FlushText();
            Append(ref head, ref tail, new Seg { Inline = inline });
        }

        while (i < text.Length)
        {
            char c = text[i];

            if (c == '\\' && i + 1 < text.Length)
            {
                char n = text[i + 1];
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

            if (c == '&' && TryReadEntity(text, i, out string entityValue, out int afterEntity))
            {
                pending.Append(entityValue);
                i = afterEntity;
                continue;
            }

            if (c == '`')
            {
                if (TryReadCodeSpan(text, i, out string code, out int next))
                {
                    AppendInline(MarkdownInline.Code(code));
                    i = next;
                    continue;
                }
            }

            // Inline math ($…$) behind the math extension. The dollarmath / markdown-it-katex flanking rules guard
            // currency ("$5 and $6"): the open '$' is not followed by whitespace, the close '$' is not preceded by
            // whitespace nor followed by a digit, and a '$$' is display math (the block parser's). A '\$' was already
            // turned into a literal '$' by the backslash-punctuation branch above, so an escaped dollar never reaches
            // here. With no inline-math extension registered the renderer degrades the node to its literal source.
            if (c == '$' && context.Math && TryReadInlineMath(text, i, out string latex, out int afterMath))
            {
                AppendInline(MarkdownInline.InlineMath(latex));
                i = afterMath;
                continue;
            }

            if (c == '<' && TryReadAutolink(text, i, out MarkdownInline? autolink, out int afterAuto))
            {
                AppendInline(autolink);
                i = afterAuto;
                continue;
            }

            if (c == '<')
            {
                int htmlLength = HtmlScanner.MatchInlineHtml(text, i);
                if (htmlLength > 0)
                {
                    AppendInline(MarkdownInline.RawHtml(text.Substring(i, htmlLength)));
                    i += htmlLength;
                    continue;
                }
            }

            // GFM extended URL autolink (www. / http:// / https:// / ftp://) at a boundary, written without <>.
            if (context.Gfm
                && (c is 'w' or 'W' or 'h' or 'H' or 'f' or 'F')
                && GfmAutolink.IsBoundary(i == 0 ? '\0' : text[i - 1])
                && GfmAutolink.TryMatchUrl(text, i, out int urlLength, out string urlHref))
            {
                string display = text.Substring(i, urlLength);
                AppendInline(MarkdownInline.LinkTo(urlHref, null, [MarkdownInline.TextRun(display)]));
                i += urlLength;
                continue;
            }

            // GFM extended email autolink (local@domain) written without <>; the local part is already in `pending`.
            if (context.Gfm && c == '@' && GfmAutolink.TryMatchEmail(text, i, out int emailFrom, out int emailTo)
                && TryRetractPending(pending, text, emailFrom, i))
            {
                string display = text.Substring(emailFrom, emailTo - emailFrom);
                AppendInline(MarkdownInline.LinkTo("mailto:" + display, null, [MarkdownInline.TextRun(display)]));
                i = emailTo;
                continue;
            }

            if (c == '!' && i + 1 < text.Length && text[i + 1] == '['
                && TryReadLink(text, i + 1, isImage: true, context, out MarkdownInline? image, out int afterImage))
            {
                AppendInline(image);
                i = afterImage;
                continue;
            }

            if (c == '[' && i + 1 < text.Length && text[i + 1] == '^'
                && TryReadFootnoteReference(text, i, context, out MarkdownInline? footnote, out int afterFootnote))
            {
                AppendInline(footnote);
                i = afterFootnote;
                continue;
            }

            if (c == '[' && TryReadLink(text, i, isImage: false, context, out MarkdownInline? link, out int afterLink))
            {
                AppendInline(link);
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
                && TryReadSubSup(text, i, c, out string subContent, out int afterSub))
            {
                AppendInline(MarkdownInline.Group(
                    c == '~' ? MarkdownInlineKind.Subscript : MarkdownInlineKind.Superscript,
                    [MarkdownInline.TextRun(subContent)]));
                i = afterSub;
                continue;
            }

            if (c is '*' or '_' || (c == '~' && context.Gfm) || ((c == '+' || c == '=') && context.ExtendedInline))
            {
                FlushText();
                int runStart = i;
                while (i < text.Length && text[i] == c)
                {
                    i++;
                }

                int count = i - runStart;
                char before = runStart > 0 ? text[runStart - 1] : ' ';
                char after = i < text.Length ? text[i] : ' ';
                (bool canOpen, bool canClose) = Flanking(c, before, after);
                var delim = new Seg
                {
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
        return (head, firstDelim);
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

    private static void ProcessEmphasis(Seg? firstDelim)
    {
        Seg? closer = firstDelim;
        while (closer is not null)
        {
            if (!closer.CanClose || closer.DelimCount == 0)
            {
                closer = closer.NextDelim;
                continue;
            }

            Seg? opener = FindOpener(closer);
            if (opener is null)
            {
                closer = closer.NextDelim;
                continue;
            }

            // Strong / ins / mark / strike consume two delimiters; emphasis consumes one.
            bool pairMark = closer.DelimChar is '~' or '+' or '=';
            int use = pairMark ? 2 : (opener.DelimCount >= 2 && closer.DelimCount >= 2 ? 2 : 1);
            MarkdownInlineKind kind = closer.DelimChar switch
            {
                '~' => MarkdownInlineKind.Strikethrough,
                '+' => MarkdownInlineKind.Insertion,
                '=' => MarkdownInlineKind.Highlight,
                _ => use == 2 ? MarkdownInlineKind.Strong : MarkdownInlineKind.Emphasis,
            };

            List<MarkdownInline> inner = Fold(opener.Next, closer);
            var wrapped = new Seg { Inline = MarkdownInline.Group(kind, inner) };

            // Splice the wrapped inline in place of everything strictly between the opener and closer.
            opener.Next = wrapped;
            wrapped.Prev = opener;
            wrapped.Next = closer;
            closer.Prev = wrapped;

            // The delimiters between opener and closer are gone (folded into the inner text); unlink them.
            UnlinkDelimitersBetween(opener, closer);

            opener.DelimCount -= use;
            opener.Text = opener.Text[use..];
            closer.DelimCount -= use;
            closer.Text = closer.Text[..closer.DelimCount];

            if (opener.DelimCount == 0)
            {
                RemoveSeg(opener);
                RemoveDelim(opener);
            }

            if (closer.DelimCount == 0)
            {
                Seg? next = closer.NextDelim;
                RemoveSeg(closer);
                RemoveDelim(closer);
                closer = next;
            }
        }
    }

    private static Seg? FindOpener(Seg closer)
    {
        Seg? opener = closer.PrevDelim;
        while (opener is not null)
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
        Seg? d = opener.NextDelim;
        while (d is not null && d != closer)
        {
            Seg? next = d.NextDelim;
            RemoveDelim(d);
            d = next;
        }
    }

    private static void RemoveSeg(Seg seg)
    {
        if (seg.Prev is not null)
        {
            seg.Prev.Next = seg.Next;
        }

        if (seg.Next is not null)
        {
            seg.Next.Prev = seg.Prev;
        }
    }

    private static void RemoveDelim(Seg delim)
    {
        if (delim.PrevDelim is not null)
        {
            delim.PrevDelim.NextDelim = delim.NextDelim;
        }

        if (delim.NextDelim is not null)
        {
            delim.NextDelim.PrevDelim = delim.PrevDelim;
        }

        delim.PrevDelim = null;
        delim.NextDelim = null;
    }

    // ---- Fold ---------------------------------------------------------------------------------------------------

    // Builds the inline list from the seg chain [first, stop): text segs and leftover delimiter segs become Text runs
    // (merging adjacent text), finished inline segs pass through.
    private static List<MarkdownInline> Fold(Seg? first, Seg? stop)
    {
        List<MarkdownInline> result = [];
        var run = new System.Text.StringBuilder();

        void FlushRun()
        {
            if (run.Length > 0)
            {
                result.Add(MarkdownInline.TextRun(run.ToString()));
                run.Clear();
            }
        }

        for (Seg? seg = first; seg is not null && seg != stop; seg = seg.Next)
        {
            if (seg.Inline is { } inline)
            {
                FlushRun();
                result.Add(inline);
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

    private static bool TryReadCodeSpan(string text, int start, out string code, out int next)
    {
        code = string.Empty;
        next = start;
        var fence = 0;
        int i = start;
        while (i < text.Length && text[i] == '`')
        {
            fence++;
            i++;
        }

        int contentStart = i;
        while (i < text.Length)
        {
            if (text[i] == '`')
            {
                int runStart = i;
                while (i < text.Length && text[i] == '`')
                {
                    i++;
                }

                if (i - runStart == fence)
                {
                    string content = text[contentStart..runStart].Replace('\n', ' ');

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

        return false;
    }

    // Reads an inline math span $…$ starting at the opening '$' (`start`), behind the math extension. The
    // dollarmath / markdown-it-katex flanking rules: the open '$' is not followed by whitespace, the close '$'
    // (the first unescaped, single '$') is not preceded by whitespace and not followed by an ASCII digit, the content
    // is non-empty and single-line, and '$$' is display math (declined here). Returns the raw LaTeX (with any inner
    // '\$' kept verbatim) and the index past the closing '$'.
    private static bool TryReadInlineMath(string text, int start, out string latex, out int next)
    {
        latex = string.Empty;
        next = start;

        // '$$' opens display math, handled by the block parser, not an inline span.
        if (start + 1 >= text.Length || text[start + 1] == '$')
        {
            return false;
        }

        // Open delimiter: the char after '$' must not be whitespace.
        char afterOpen = text[start + 1];
        if (afterOpen is ' ' or '\t' or '\n' or '\r')
        {
            return false;
        }

        for (int j = start + 1; j < text.Length; j++)
        {
            char c = text[j];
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
            char beforeClose = text[j - 1];
            if (beforeClose is ' ' or '\t')
            {
                return false;
            }

            if (j + 1 < text.Length && char.IsAsciiDigit(text[j + 1]))
            {
                return false;
            }

            string content = text[(start + 1)..j];
            if (content.Length == 0)
            {
                return false;
            }

            latex = content;
            next = j + 1;
            return true;
        }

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
        int i = start + 1;
        bool closed = false;
        while (i < text.Length)
        {
            char c = text[i];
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
        int length = at - from;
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

        int labelStart = start + 2; // skip "[^"
        int j = labelStart;
        while (j < text.Length && text[j] != ']' && !char.IsWhiteSpace(text[j]))
        {
            j++;
        }

        if (j == labelStart || j >= text.Length || text[j] != ']')
        {
            return false;
        }

        string label = text[labelStart..j];
        int number = context.Footnotes.Reference(LinkReferenceDefinitions.NormalizeLabel(label));
        if (number == 0)
        {
            return false; // no matching definition: leave "[^label]" as literal text.
        }

        footnote = MarkdownInline.Footnote(label, number);
        next = j + 1;
        return true;
    }

    private static bool TryReadAutolink(string text, int start, out MarkdownInline autolink, out int next)
    {
        autolink = null!;
        next = start;
        int close = text.IndexOf('>', start + 1);
        if (close < 0)
        {
            return false;
        }

        string inner = text[(start + 1)..close];
        if (inner.Length == 0 || inner.Contains(' ', StringComparison.Ordinal) || inner.Contains('<', StringComparison.Ordinal))
        {
            return false;
        }

        bool isUri = IsAbsoluteUri(inner);
        bool isEmail = !isUri && IsEmail(inner);
        if (!isUri && !isEmail)
        {
            return false;
        }

        string destination = isEmail ? "mailto:" + inner : inner;
        autolink = MarkdownInline.LinkTo(destination, null, [MarkdownInline.TextRun(inner)]);
        next = close + 1;
        return true;
    }

    private static bool TryReadLink(string text, int start, bool isImage, ParseContext context, out MarkdownInline link, out int next)
    {
        link = null!;
        next = start;

        // start points at '['. The link text may contain balanced brackets (e.g. an image inside a link), so the close
        // is found by bracket depth, skipping code spans and escapes.
        int textEnd = FindClosingBracket(text, start + 1);
        if (textEnd < 0)
        {
            return false;
        }

        string label = text[(start + 1)..textEnd];
        int after = textEnd + 1;

        // Inline link: [text](dest "title")
        if (after < text.Length && text[after] == '(')
        {
            int j = after + 1;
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
                if (!MarkdownLinkSyntax.TryParseTitle(text, ref j, out string parsedTitle))
                {
                    return false;
                }

                title = parsedTitle;
                MarkdownLinkSyntax.Spnl(text, ref j);
            }

            if (j >= text.Length || text[j] != ')')
            {
                return false;
            }

            link = MakeLink(isImage, destination, title, label, context, imageWidth, imageHeight);
            next = j + 1;
            return true;
        }

        // Reference link: full [text][ref], collapsed [text][], or shortcut [text]. Resolve the label against the
        // collected definitions; an unresolved reference leaves the '[' literal (the caller re-scans the text).
        string refLabel;
        int refEnd;
        if (after < text.Length && text[after] == '[')
        {
            if (after + 1 < text.Length && text[after + 1] == ']')
            {
                refLabel = label; // collapsed [text][]
                refEnd = after + 2;
            }
            else if (MarkdownLinkSyntax.TryParseLabel(text, after, out string inner, out int afterRef))
            {
                refLabel = inner; // full [text][ref]
                refEnd = afterRef;
            }
            else
            {
                return false;
            }
        }
        else
        {
            refLabel = label; // shortcut [text]
            refEnd = after;
        }

        if (context.Definitions.TryGetValue(LinkReferenceDefinitions.NormalizeLabel(refLabel), out LinkDefinition def))
        {
            link = MakeLink(isImage, def.Destination, def.Title, label, context);
            next = refEnd;
            return true;
        }

        return false;
    }

    private static MarkdownInline MakeLink(bool isImage, string destination, string? title, string label, ParseContext context, int? width = null, int? height = null)
    {
        IReadOnlyList<MarkdownInline> children = ParseRaw(label, context);
        return isImage
            ? MarkdownInline.ImageTo(destination, title, PlainText(children), width, height)
            : MarkdownInline.LinkTo(destination, title, children);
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

        int k = j + 1;
        int? w = ReadDimension(text, ref k);
        if (k >= text.Length || (text[k] != 'x' && text[k] != 'X'))
        {
            return false;
        }

        k++;
        int? h = ReadDimension(text, ref k);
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
        int start = k;
        while (k < text.Length && text[k] is >= '0' and <= '9')
        {
            k++;
        }

        return k > start && int.TryParse(text.AsSpan(start, k - start), out int value) ? value : null;
    }

    // Finds the bracket closing a link text run: balanced (a nested '[' raises the depth), skipping escapes and code
    // spans so a ']' inside backticks or an escaped ']' does not close it. Returns -1 if there is no matching ']'.
    private static int FindClosingBracket(string text, int start)
    {
        var depth = 0;
        int i = start;
        while (i < text.Length)
        {
            char c = text[i];
            if (c == '\\')
            {
                i += 2;
                continue;
            }

            if (c == '`' && TryReadCodeSpan(text, i, out _, out int afterCode))
            {
                i = afterCode;
                continue;
            }

            if (c == '[')
            {
                depth++;
            }
            else if (c == ']')
            {
                if (depth == 0)
                {
                    return i;
                }

                depth--;
            }

            i++;
        }

        return -1;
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
        foreach (MarkdownInline inline in inlines)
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
        bool afterWhitespace = char.IsWhiteSpace(after);
        bool afterPunctuation = IsAsciiPunctuation(after);
        bool beforeWhitespace = char.IsWhiteSpace(before);
        bool beforePunctuation = IsAsciiPunctuation(before);

        bool leftFlanking = !afterWhitespace && (!afterPunctuation || beforeWhitespace || beforePunctuation);
        bool rightFlanking = !beforeWhitespace && (!beforePunctuation || afterWhitespace || afterPunctuation);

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
        int semicolon = text.IndexOf(';', start + 1);
        if (semicolon < 0 || semicolon - start > 32)
        {
            return false;
        }

        string body = text[(start + 1)..semicolon];
        if (body.Length == 0)
        {
            return false;
        }

        if (body[0] == '#')
        {
            bool hex = body.Length > 1 && (body[1] == 'x' || body[1] == 'X');
            string digits = hex ? body[2..] : body[1..];
            if (digits.Length is 0 or > 7)
            {
                return false;
            }

            if (!uint.TryParse(digits, hex ? System.Globalization.NumberStyles.HexNumber : System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out uint code))
            {
                return false;
            }

            value = code is 0 or > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF) ? "\uFFFD" : char.ConvertFromUtf32((int)code);
            next = semicolon + 1;
            return true;
        }

        if (!HtmlEntities.TryGet(body, out string named))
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
        int colon = s.IndexOf(':', StringComparison.Ordinal);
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
        int at = s.IndexOf('@', StringComparison.Ordinal);
        return at > 0 && at < s.Length - 1 && s.IndexOf('@', at + 1) < 0 && s.Contains('.', StringComparison.Ordinal);
    }
}
