---
name: rodel-inference-startup
description: >-
  The opening sequence and closing checklist for a Rodel.Inference feature — worktree off latest
  main, green baseline, research the upstream implementation AND its issue tracker, the four-part
  commit gate, bilingual docs, and post-merge cleanup.
---

# Rodel.Inference feature startup (and shutdown) checklist

One **feature** is one task on its own feature-named branch and worktree, opened off the latest
`main`, researched before it is coded, gated to 0 warnings / 0 errors before every commit, and
finished with bilingual documentation and a self-review. This skill is the repeatable opening and
closing structure.

Run the opening every time, including for a change that looks small. The steps most often skipped —
the green baseline, reading the upstream issue tracker, and asking whether the design is justified —
are precisely the ones that have caught real defects here.

> The **opening prompt** (开场白) a session starts a feature *from* is authored on the other side by
> [`rodel-inference-kickoff`](../rodel-inference-kickoff/SKILL.md). This skill is what that prompt
> tells the new session to run.

## The opening sequence

### 1. Fetch, and confirm where `main` is

```powershell
cd C:\Users\zrich\source\repos\Rodel.Inference
git fetch origin --prune
git --no-pager log --oneline -3
```

The primary checkout **stays on `main`**. Never start a feature there.

### 2. Open a worktree off the latest `origin/main`

```powershell
git worktree add C:\Users\zrich\source\repos\Rodel.Inference-<slug> -b richasy/<slug> origin/main
```

`<slug>` names the **feature**, lowercase and hyphenated — `llama-worker`, `model-store`,
`store-paths`. Verify the new worktree's HEAD is the expected `main` commit before continuing.

**Absolute-path discipline:** every `grep`, `view`, `edit`, `glob` and write uses the worktree's
absolute path. A relative path resolves against the process working directory, which is usually the
primary `main` checkout, and silently edits the wrong tree.

If other worktrees are in flight, do not touch their files.

### 3. Establish a green baseline before touching anything

A later failure is then unambiguously yours.

```powershell
cd C:\Users\zrich\source\repos\Rodel.Inference-<slug>
dotnet build Rodel.Inference.slnx        # expect 0 warnings / 0 errors
dotnet test Rodel.Inference.slnx         # expect the known green count
```

Do **not** pass `--nologo` to `dotnet test`: the .NET 10 SDK forwards it to the test application,
which then reports zero tests with exit code 5, and the symptom reads like a discovery failure.

If the feature touches the documentation site, install its dependencies now — each worktree has its
own `node_modules`, and `git worktree remove` takes them with it:

```powershell
cd website
npm install
```

### 4. Research first — implementation **and** issue tracker

Do not jump to code. Two surfaces, and the second is the one most people skip:

**The implementation.** `repos\ollama` and `repos\llama.cpp` are cloned locally and are the
authority for anything this project also has to do. Read the implementation *and its tests*.

**The issue tracker.** The implementation shows what upstream did; the issues show where they were
wrong. Search, sort by reactions, and read the failures rather than the feature requests:

```powershell
$h = @{ 'User-Agent' = 'ps'; 'Accept' = 'application/vnd.github+json' }
$q = 'repo:ollama/ollama <topic> in:title'
$u = "https://api.github.com/search/issues?q=$([uri]::EscapeDataString($q))&sort=reactions&order=desc&per_page=10"
(Invoke-RestMethod $u -Headers $h).items |
  ForEach-Object { '[{0}] {1}+ #{2} {3}' -f $_.state, $_.reactions.total_count, $_.number, $_.title }
```

This is mandatory for anything a user configures, names, installs or troubleshoots. It has paid for
itself every time: the storage-location search returned 35 issues naming `OLLAMA_MODELS` in the
title alone, and four recurring failure modes that all became design decisions and tests. None were
guessable.

Then **synthesize this project's own approach, surface the load-bearing forks with a recommendation
each, and report the plan for confirmation before implementing.**

Exception: for a standard infrastructure choice with a clear best-practice answer and no real
trade-off, research and implement directly rather than stopping to make the user pick.

### 5. Claim the ADR number at merge, never up front

While drafting, use a placeholder (`NNNN-<slug>.md`, `# ADR NNNN`). At merge, take `main`'s live
max + 1. Reserving a number leaves a permanent gap whenever a worktree is abandoned.

```powershell
git ls-tree --name-only origin/main docs/decisions/ | Sort-Object | Select-Object -Last 3
```

## The hard gates

**Commit gate — all four clean, before every commit:**

```powershell
dotnet format Rodel.Inference.slnx --verify-no-changes   # exits 0
dotnet build Rodel.Inference.slnx                        # 0 warnings / 0 errors
dotnet test Rodel.Inference.slnx                         # all green
cd website; npm run build                                # only if user-visible behaviour changed
```

Check the format exit code before committing. Chaining commands in one PowerShell invocation runs
them all regardless of failure, so a red format result can scroll past and get committed anyway.

**AOT gate**, when the executable changed:

```powershell
$env:PATH = "C:\Program Files (x86)\Microsoft Visual Studio\Installer;$env:PATH"
dotnet publish src\Rodel.Inference.Server\Rodel.Inference.Server.csproj -c Release -r win-x64
.\bin\Rodel.Inference.Server\Release\net10.0\win-x64\publish\rin.exe --help
```

Do **not** pass `-p:PublishAot=true` on the command line — a command-line `-p:` is a global property
applied to every project in the graph. It already lives in the Server csproj. `vswhere.exe` must be
on `PATH` or only the final link fails, misleadingly.

**Browser gate for the documentation site.** `npm run build` passing does not mean the site works —
it cannot see client-side interaction. A React error on language switching shipped through a green
build. Exercise the affected interaction in a real browser before claiming a site change is done.

**Commit messages** are English, written to a file outside the worktree, and end with:

```
Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>
```

## The closing sequence — self-initiated, do not wait to be asked

When the implementation and tests pass, **before** declaring done:

### 1. Ask whether the design is justified

Not just whether it works. Of every element added:

- **What breaks if this is removed?** If the answer is "one line of extra typing", remove it.
- **Does it duplicate something that already exists?**
- **Does a rule exist only to disambiguate it?** That rule is the price, and it is usually higher
  than the feature.
- **Can the convenience move to write time?** Ambiguity resolved when a value is saved cannot recur
  when it is read.

Report the answer even when it means undoing recent work. Three environment variables doing two
jobs cost a precedence tier, a special-case rule, and the only precedence defect this repository has
had — and deleting one an hour after merging it was the right call.

### 2. Docs are part of "done"

Update `website/` in **both languages**, in the same pull request, with every console block copied
from a real run. English is the source; the Chinese page is a full translation, not a subset.

Add DO/DON'T assertions to `.github/instructions/pitfalls.instructions.md`, **citing the upstream
issue** where one applies.

### 3. Verify the documentation matches the code

If the CLI, README or docs state an ordering, a limit or a default, a test asserts that exact value.
The CLI's precedence table once claimed the opposite of what the resolver did; both were written
carefully and nothing checked.

### 4. Gap analysis against the references

Read the corresponding implementation **and its tests** in `repos\ollama` and `repos\llama.cpp`.
Classify each gap **MISSING-COMMON** (add now), **MISSING-NICHE** (defer with an ADR note) or
**OK**.

### 5. Re-run the full gate, then open the PR

The PR title and body **become the squash commit** — the repository is configured with
`squash_merge_commit_title = PR_TITLE` and `PR_BODY`. A thin body produces thin history. Explain the
problem, the approach, what was rejected and how it was verified; paste real output.

```powershell
gh pr create --base main --head richasy/<slug> --title "<imperative sentence>" --body-file <file>
gh pr merge <number> --squash --delete-branch
```

### 6. Clean up after the merge — self-initiated, every time

From the primary checkout:

```powershell
cd C:\Users\zrich\source\repos\Rodel.Inference
git worktree remove C:\Users\zrich\source\repos\Rodel.Inference-<slug>
git branch -D richasy/<slug>
git fetch origin --prune
git merge --ff-only origin/main
```

Order matters: `worktree remove` **before** `branch -D`, because a branch checked out in a worktree
cannot be deleted. Use `-D`, not `-d`: a squash commit is not an ancestor of the branch, so `-d`
refuses even though the content is on `main`.

`worktree remove` fails while a process holds a file in that tree — stop any dev server started
there first. If it has already been removed from git's records but the directory survives, delete it
with `Remove-Item -Recurse -Force` and run `git worktree prune`.

## DO / DON'T

- **DO** open every feature in its own worktree off the latest `origin/main`; **DON'T** work in the
  primary checkout, and never touch a sibling worktree.
- **DO** read the upstream **issue tracker**, not only the upstream implementation; **DON'T** design
  a user-facing behaviour without it — the failures are recorded there and are not guessable.
- **DO** ask whether each element earns its place before declaring done; **DON'T** defend something
  merged an hour ago instead of deleting it.
- **DO** verify a documentation-site change in a browser; **DON'T** treat `npm run build` as proof
  the site works — it cannot see client-side interaction.
- **DO** check the format exit code before committing; **DON'T** chain the gate into one command and
  assume it passed.
- **DO** clean up after the merge every time; **DON'T** leave a merged worktree on disk — it is a
  stale build of code that no longer exists and will eventually be edited by mistake.
