---
applyTo: "**"
---

# Design discipline (Rodel.Inference)

Three practices, each of which caught a real defect in this repository. They are recorded because
they are cheap to skip and expensive to skip.

## 1. Read the upstream issue tracker before designing

`ollama/ollama` and `ggml-org/llama.cpp` have collectively answered most of the questions this
project will face, and their issue trackers record which answers were wrong. Reading them is faster
than rediscovering the same failures.

**Do this before implementing anything users configure, name, install or troubleshoot.** Search the
tracker for the feature, sort by reactions, and read the failures rather than the feature requests.

```powershell
$h = @{ 'User-Agent' = 'ps'; 'Accept' = 'application/vnd.github+json' }
$q = 'repo:ollama/ollama <topic> in:title'
$u = "https://api.github.com/search/issues?q=$([uri]::EscapeDataString($q))&sort=reactions&order=desc&per_page=10"
(Invoke-RestMethod $u -Headers $h).items |
  ForEach-Object { '[{0}] {1}+ #{2} {3}' -f $_.state, $_.reactions.total_count, $_.number, $_.title }
```

What this produced in practice: searching for the storage-location feature returned **35 issues
naming `OLLAMA_MODELS` in the title alone**, and four recurring failure modes — a daemon not seeing
the user's environment, a directory that cannot be created killing the process, nobody being able to
tell which setting won, and non-ASCII paths breaking the native worker. Every one of them became a
design decision and a test. None would have been guessed.

**Cite the issue.** A DO/DON'T backed by `ollama#2147` carries the evidence with it; the same
sentence without a citation reads as an opinion and gets argued with later.

## 2. Ask whether the design is justified, not just whether it works

A feature that works can still be wrong. Before declaring a design done, ask of every element:

- **What breaks if this is removed?** If the answer is "one line of extra typing", remove it.
- **Does this duplicate something that already exists?** Three environment variables where two do
  the job cost a precedence tier, a special-case rule, and the only precedence defect this
  repository has had.
- **Is there a rule that exists only to disambiguate this?** That rule is the price, and it is
  usually higher than the feature.
- **Can the convenience move to write time?** Ambiguity resolved when a value is *saved* cannot
  recur when it is *read*.

Report the answer even when it means undoing recent work. Deleting a feature merged an hour ago is
cheaper than explaining it forever.

## 3. What the documentation says must be what the code does

The precedence table printed by the CLI once claimed the opposite of what the resolver did. Both had
been written carefully; they simply disagreed, and nothing checked.

- **Pin advertised behaviour with a test.** If the CLI, README or docs site states an ordering, a
  test asserts that exact ordering.
- **Prefer one source of truth to two consistent ones.** Precedence is now a single ordered list, so
  there is nothing to keep in sync.
- **Test every ordered pair, not adjacent ones.** Comparing each layer only with the one below it
  leaves the diagonal untested — which is exactly where the defect lived.

## Documentation is part of "done"

A change that alters what a user sees is not complete until `website/` reflects it, **in both
languages**, in the same pull request.

| Change | Docs to update |
|---|---|
| New or changed command, flag or exit code | `content/docs/reference/cli.mdx` + `.zh.mdx` |
| Changed behaviour a user can observe | the relevant guide page, both languages |
| New concept a user must understand | a new guide page, both languages |
| Internal refactor with no user-visible effect | none |

Rules:

- **English first, Chinese alongside.** English is the source; the Chinese page is a translation of
  the same content, not a subset. A missing translation is a broken page for half the audience.
- **Show real output.** Every console block in the docs is copied from an actual run. Invented
  output drifts from reality and cannot be checked.
- **Explain why, not just how.** The docs carry the same reasoning as the ADRs: a reader who
  understands why the tool refuses to guess at a model name will not file an issue asking it to.
- **Link the reasoning.** A surprising behaviour gets a `<Callout>` explaining what it prevents.

Build and verify the static site before committing a docs change (and register any new page pair in
`website/src/lib/navigation.ts`):

```powershell
cd website
npm run lint
npm run types:check
npm run build
npm run check:static
```

Engineering records stay in `docs/` — ADRs, source-tree rules and investigation notes are for
contributors, not users, and are English-only.
