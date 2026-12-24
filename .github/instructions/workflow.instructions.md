---
applyTo: "**"
---

# Development workflow (Rodel.Inference)

Universal workflow orchestration lives in `eng-core`; full commands and GitHub repository settings
for this repo are archived in [`docs/workflow.md`](../../docs/workflow.md). Enforce these
repository-specific rules on every change:

- **Primary checkout stays on `main`**: Never run `git switch -c`, `git checkout -b`, or create a
  feature branch inside the main checkout (`C:\...\Rodel.Inference`). If found off `main`, switch
  back, fast-forward from `origin/main`, and move the branch into its own worktree.
- **Worktree & branch naming**: Branch from latest `origin/main` into `..\Rodel.Inference-<slug>`
  with branch `richasy/<slug>` (short lowercase hyphenated feature name).
- **Squash-merge PR only**: Merge commits and rebase merges are disabled on `Richasy/Rodel.Inference`;
  never push directly to `main`. Write the PR title as an imperative sentence (no type prefix) and
  the PR body explaining *why*, rejected alternatives, and verification — both become the squash
  commit message.
- **Commit gate**: Pass [`verification.instructions.md`](verification.instructions.md) (style,
  0-warning build, MTP `dotnet test`, advisories, and bilingual `website/` build when user-visible)
  before committing.
- **Merge-time ADR numbering**: Use a placeholder during development and claim `max + 1` on `main`
  at merge time so ranges never leave gaps.
- **Post-merge cleanup**: After `gh pr merge <n> --squash --delete-branch`, remove the worktree
  (`git worktree remove ..\Rodel.Inference-<slug>`), delete the local branch, run
  `git fetch origin --prune`, and fast-forward the main checkout (`git merge --ff-only origin/main`).
