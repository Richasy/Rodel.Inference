---
applyTo: "**"
---

# Development workflow (Rodel.Inference)

Every change after the foundation commit ships as a **squash-merged pull request** from its own
**git worktree**. This file is the process contract; the quality bar a PR must clear is in
[`verification.instructions.md`](verification.instructions.md).

## Why worktrees rather than branch switching

A worktree gives each feature its own directory with its own `bin/` and `obj/`. Switching branches
in a single checkout invalidates build output on every switch, and makes two features impossible to
build or test at the same time. With worktrees, several features stay simultaneously buildable and
the main checkout is always a clean, up-to-date `main` to compare against.

## Naming

| Thing | Pattern | Example |
|---|---|---|
| Worktree directory | `C:\Users\<user>\source\repos\Rodel.Inference-<slug>` | `…\Rodel.Inference-llama-worker` |
| Branch | `richasy/<slug>` | `richasy/llama-worker` |

`<slug>` is short, lowercase and hyphenated, naming the feature rather than the change type.

## Hard rules

- **The main checkout stays on `main`.** Never run `git switch -c` / `git checkout -b` /
  `git branch` to start a feature in `C:\…\Rodel.Inference`. Several worktrees can be in flight at
  once, and moving the main checkout onto a feature branch pollutes all of them.
  If the main checkout is found off `main`, correct it immediately: `git switch main`, then
  `git merge --ff-only origin/main`, then move the feature branch into its own worktree with
  `git worktree add C:\…\Rodel.Inference-<slug> richasy/<slug>` — no branch or commit is lost.
- **Branch from the latest `origin/main`**, not from whatever the main checkout happens to be at.
- **Squash merge only.** The repository has merge commits and rebase merges disabled, so a PR
  lands as exactly one commit on `main`. Write the PR title and body as the commit message you
  want in history: the squash commit is generated from them.
- **Never push to `main` directly.**
- **Clean up after the merge.** A merged worktree left on disk is a stale build of code that no
  longer exists, and will eventually be edited by mistake.

## The loop

### 1. Start

```powershell
cd C:\Users\zrich\source\repos\Rodel.Inference
git fetch origin
git worktree add C:\Users\zrich\source\repos\Rodel.Inference-<slug> -b richasy/<slug> origin/main
cd C:\Users\zrich\source\repos\Rodel.Inference-<slug>
```

### 2. Build

Work in the worktree. Before every commit, the gate from `verification.instructions.md` must be
clean — format, build at 0 warnings / 0 errors, and tests.

```powershell
dotnet format Rodel.Inference.slnx --verify-no-changes
dotnet build Rodel.Inference.slnx
dotnet test Rodel.Inference.slnx
```

> Do not pass `--nologo` to `dotnet test`; the .NET 10 SDK forwards it to the test application,
> which then reports zero tests.

If the change alters user-visible behaviour, update `website/` in **both languages** and verify it:

```powershell
cd website
npm run build
```

### 3. Open the PR

```powershell
git push -u origin richasy/<slug>
gh pr create --base main --head richasy/<slug> --title "<title>" --body "<body>"
```

The title is an imperative sentence describing the change (`Add the llama-server worker driver`),
not a type prefix. The body explains **why**, not what the diff already shows: the problem, the
approach, the alternatives rejected, and how it was verified. Since the squash commit is generated
from the title and body, a thin body produces a thin history.

### 4. Merge and clean up

```powershell
gh pr merge <number> --squash --delete-branch
```

`--delete-branch` removes the remote branch; the repository also has automatic head-branch deletion
enabled, so this is belt and braces. Then remove the local worktree and the local branch, and fast-
forward the main checkout:

```powershell
cd C:\Users\zrich\source\repos\Rodel.Inference
git worktree remove C:\Users\zrich\source\repos\Rodel.Inference-<slug>
git branch -D richasy/<slug>
git fetch origin --prune
git merge --ff-only origin/main
```

`git fetch --prune` drops the local remote-tracking ref for the deleted branch. Verify with
`git worktree list` that only the main checkout remains for that slug.

If `git worktree remove` refuses because the tree is dirty, inspect the changes first — refusing is
the safety net catching unsaved work. Only then force it with `--force`.

## Repository settings this workflow relies on

Configured on `Richasy/Rodel.Inference`:

| Setting | Value | Why |
|---|---|---|
| `allow_squash_merge` | `true` | The only permitted merge strategy. |
| `allow_merge_commit` | `false` | Keeps `main` linear; one commit per change. |
| `allow_rebase_merge` | `false` | Would put a branch's intermediate commits on `main`. |
| `delete_branch_on_merge` | `true` | Remote branches are cleaned up without relying on memory. |
| `squash_merge_commit_title` | `PR_TITLE` | The squash commit title is the PR title. |
| `squash_merge_commit_message` | `PR_BODY` | The squash commit body is the PR body. |
