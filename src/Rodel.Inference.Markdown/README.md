# Vendored Markdown parser

`Parsing/`, `Ast/` and `MarkdownParseOptions.cs` are vendored from
[`Richasy/Sprout`](https://github.com/Richasy/Sprout) — `packages/Sprout.Markdown` — which is MIT
licensed and written by this repository's author. They are a CommonMark + GFM parser and its AST.

## Why vendored rather than referenced

`Sprout.Markdown` project-references the Sprout UI framework core, because it renders the same AST
to a self-drawn widget tree. Referencing it would pull an entire GUI framework into a console
application and into the shipped NuGet packages. Only the parser and the AST are wanted here, and
those depend on nothing but the BCL.

## Why not Markdig

`Sprout.Markdown`'s own project file records the reason: reflection-based, and this executable
publishes with NativeAOT. A second Markdown parser in the same author's ecosystem would also be two
places for one bug to be fixed.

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
