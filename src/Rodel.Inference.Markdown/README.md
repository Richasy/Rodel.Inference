# Vendored Markdown parser

`Parsing/`, `Ast/` and `MarkdownParseOptions.cs` are vendored from
[`Richasy/Sprout`](https://github.com/Richasy/Sprout) — `packages/Sprout.Markdown` — which is MIT
licensed and written by this repository's author. They are a CommonMark + GFM parser and its AST.

## Why vendored rather than referenced

`Sprout.Markdown` project-references the Sprout UI framework core, because it renders the same AST
to a self-drawn widget tree. Referencing it would pull an entire GUI framework into a console
application and into the shipped NuGet packages. Only the parser and the AST are wanted here, and
those depend on nothing but the BCL.

## Parser boundary

The existing BCL-only parser gives the console a shared AST and fixes without a GUI dependency.
Parser alternatives should be evaluated against the actual CommonMark/GFM fixtures and NativeAOT
publish, rather than assumed compatible or incompatible from their implementation strategy.

The typographer adapts markdown-it replacement algorithms. Its original copyright and complete
MIT terms are retained in [THIRD-PARTY-NOTICES.txt](../../THIRD-PARTY-NOTICES.txt).

## What was changed on the way in

Kept as close to the source as possible, so a later upstream fix is a readable merge:

| Change | Why |
|---|---|
| `namespace Sprout.Markdown` → `namespace Rodel.Inference.Markdown` | This repository's flat-namespace rule. |
| `MarkdownParseOptions.Containers` retyped from `EquatableArray<string>` to `IReadOnlyList<string>` | `EquatableArray<T>` is a Sprout collection type; the property is the only thing in the file that needed it. |
| `ContainerDefinition.cs` not copied | It is `Brush` and `PathData` — the styling of a callout card, a GUI concern. |
| `Parsing/EmojiPass.cs` and its one call site removed, with the `Emoji` option | It needs a table baked by a Sprout source generator. The feature is opt-in and off by default, and a model emits real emoji rather than `:shortcode:`. A flag that silently did nothing would be worse than no flag. |
| Doc comments naming Sprout types or a widget tree reworded | They described a renderer that does not exist here. |

## What is *not* vendored

The renderer. Sprout maps this AST to widgets; `Rodel.Inference.Server` maps it to the console.
That mapping is the only part written here.
