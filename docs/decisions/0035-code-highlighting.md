# ADR 0035 — Code is coloured by four categories, and a diagram is not drawn

- **Status:** Accepted
- **Date:** 2026-07-31
- **Context:** A rendered answer showed code blocks in one flat colour, and a `mermaid` block as
  ordinary text. Both were raised together. They turn out to be different questions with opposite
  answers.

## D1 — The highlighter is written here, because nothing off the shelf survives the constraints

**Decision.** A hand-written scanner in `CodeSyntaxScanner`, not a library.

**Rationale.** The executable publishes with NativeAOT and its size is scrutinised. Measured against
that:

| Candidate | Why it does not fit |
|---|---|
| `TextMateSharp` | Needs the native Onigwrap library shipped beside the binary |
| Roslyn `Microsoft.CodeAnalysis` | Not AOT-safe ([roslyn#68154](https://github.com/dotnet/roslyn/issues/68154)), about 13 MB, and C# only |
| `TreeSitter.DotNet` | Needs native grammar libraries |
| `ColorCode.Core` | Emits HTML; there is no token API |
| Spectre.Console | Has no highlighting feature at all |

No .NET library was found that is simultaneously NativeAOT-compatible and able to emit typed token
spans. The constraint eliminates the category, not a particular package.

The comparison tools each pay for a full grammar engine: `glamour` (and therefore `gh`) embeds
chroma at roughly 2 MB, `bat` compiles Sublime syntax definitions into a multi-megabyte
`syntaxes.bin`, and `rich` delegates to Pygments. ollama pays nothing and gets nothing:
`cmd/tui/chat/markdown.go` discards the fence's language tag and paints every block one uniform
background colour.

## D2 — Four categories, and an unknown language is left alone

**Decision.** Comments, string literals, numeric literals and a per-language keyword list. A fence
whose language is not in the table is rendered exactly as before.

**Rationale.** Those four carry nearly all of the legibility; operators, type names and call sites
need a real parser per language and add little at terminal resolution. Twenty-one language entries
cover what a model actually emits — chroma ships 200+ lexers and bat 150+, and both projects'
maintainers put the genuinely-used set at around twenty.

Leaving an unknown language uncoloured is `rich`'s behaviour when Pygments has no lexer, and it is
the honest one: guessing which words are keywords reads as though the tool understood the code.

## D3 — Styled segments, never a markup string

**Decision.** The body is built as a `Paragraph` of `(text, Style)` appends.

**Rationale.** This replaces a guarantee that used to be structural. The body was previously handed
to the console as raw `Text`, which could not be misread; colouring it could be, and code is exactly
where a stray `[` lives. `Paragraph.Append` takes a `Style` object rather than markup, so the text
is never parsed as anything.

The scanner returns **contiguous offsets covering the input exactly**, and a test asserts that
property across every language and a battery of hostile samples — unterminated strings, unterminated
block comments, mixed line endings, CJK and emoji. "The code survives verbatim" is therefore a
property of the shape rather than something each language entry has to be careful about.

## D4 — The sixteen named colours, not a scheme

**Decision.** `Color.Blue`, `Color.Green`, `Color.Aqua`, `Color.Grey` — the terminal's own palette.

**Rationale.** A fixed hex scheme is legible on the background its author used and can be invisible
on the opposite one. This project already has a rule that colour must be the redundant channel
rather than the only one; here it is the only channel available, so it has to follow the user's
theme. Redirected output carries no colour at all, which Spectre already handles and a test pins.

## D5 — Mermaid is shown as source, and this is not a deferral

**Decision.** A `mermaid` block renders as an ordinary code block. There is no terminal diagram
renderer, and one is not planned.

**Rationale.** Laying out a flowchart on a character grid is the Sugiyama framework: cycle removal,
rank assignment, dummy-node insertion, crossing minimisation — NP-hard even in the two-layer case —
coordinate assignment and orthogonal edge routing. What that costs in practice:

- `AlexanderGrooff/mermaid-ascii` is thousands of lines of Go and covers flowcharts, sequence
  diagrams and experimental ER diagrams. It does not support `classDiagram`, `stateDiagram`,
  `gantt`, `pie`, `mindmap`, `timeline`, `gitGraph` or the other dozen types Mermaid has.
- `d2`'s ASCII output is **alpha**, drops all styling, and mangles labels containing newlines
  ([terrastruct/d2#2784](https://github.com/terrastruct/d2/issues/2784)). It also does not read
  Mermaid syntax.
- `mermaid-cli` needs Puppeteer and a 170–282 MB headless Chromium.
- Nothing exists in .NET at all.
- The reported failures are overlapping edges, truncated labels, subgraph overlap and **wide
  characters breaking the grid** — which would make the output worst for CJK labels, on a project
  whose users write them.

The decisive argument is not the cost. **A flowchart's Mermaid source is already an edge list**
(`A --> B`), so the only thing a terminal could add is the drawing — which is exactly the expensive
and fragile part. A drawn diagram that is wrong is worse than the source, because the source can be
pasted into any renderer unchanged.

This is recorded as a decision rather than a to-do so that it is answered once.

## Consequences

Twenty-one languages colour; everything else is untouched. Tests go from 1235 to 1245, of which the
one that matters asserts losslessness rather than appearance. `rin` now does something ollama's CLI
does not do at all.
