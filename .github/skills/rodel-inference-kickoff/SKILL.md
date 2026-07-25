---
name: rodel-inference-kickoff
description: >-
  Write the kickoff prompt (开场白) a fresh Rodel.Inference session starts a feature from — direction,
  foundation, forks and candidate leanings, never pre-baked research conclusions. Use when asked to
  write a feature's opening message.
---

# Rodel.Inference feature kickoff (writing the opening prompt)

A **kickoff** (开场白) is the prompt the user pastes into a **fresh session** to start one feature.
This skill is the **authoring** side — how *this* session writes that prompt. The new session then
follows [`rodel-inference-startup`](../rodel-inference-startup/SKILL.md) to execute it. The two are
a pair: this skill writes the brief, that one is the checklist the brief points at.

The kickoff is **not a committed artifact**. It is a throwaway hand-off prompt, so write its prose
in **Chinese**, terms in English. The English-only rule applies to repository artifacts — code,
docs, ADRs, commit and PR text — not to this.

## The cardinal rule

**Give direction, foundation, forks and candidate leanings — never pre-computed, pre-verified
conclusions.** The new session researches from scratch and reports a plan.

- **DO** point at *where* to look (the local `ollama` / `llama.cpp` clones, the relevant ADR, the
  nearest existing component here), name the *load-bearing forks*, and offer a *candidate
  recommendation per fork* — each framed as "synthesize after research, then report for
  confirmation".
- **DON'T** paste your own finished findings, resolved signatures or "here is the answer, copy it".
  If you explored while drafting, **drop those conclusions from the kickoff.** Pre-baking them
  defeats the from-scratch research the next session must do.

Constraints are not conclusions. Known pitfalls, hard rules and architectural red lines belong in
the kickoff; verified answers do not.

## Sections

◆ include almost always · ○ include when it applies. Merge short ones; keep it scannable.

1. **◆ One-line definition, and what it is not.** What this feature is in one sentence, and how it
   differs from what already exists.
   > 「开始新功能：**调度器** —— 决定哪个模型加载在哪个设备上、何时驱逐。不是 worker 监管（已完成），是它上面那层。」

2. **◆ Session conventions, one line.** 照 `rodel-inference-startup` skill 开局；始终中文回复
   （术语 English）；所有提交物 English；**先报方案再动手，别跳到写代码**。

3. **◆ Worktree + discipline.** Either **new** (`开新 worktree C:\…\Rodel.Inference-<slug>`, branch
   `richasy/<slug>`, 基于最新 `origin/main`) or **continue** (`别新建，续在 Rodel.Inference-<slug>`).
   Always add **absolute-path discipline** — every grep/view/edit/write uses the worktree's absolute
   path, because a relative path silently hits the primary `main` checkout — and name any sibling
   worktrees in flight as off-limits.

4. **◆ Opening ops.** `git fetch origin --prune`, then a **green baseline before touching anything**
   (build 0/0 + the known test count), so a later failure is unambiguously the new session's. State
   the current test count so a drop is obvious. Mention `npm install` in `website/` if the feature
   touches the site — each worktree has its own `node_modules`.

5. **◆ ADR posture.** Placeholder `NNNN`; **claim the number at merge** as `main`'s live max + 1,
   never reserve. State the current highest ADR so the new session knows the neighbourhood.

6. **◆ Foundation — "this builds on that, don't rebuild it".** List what already exists and must be
   reused (the model store, the worker supervisor, the canonical event stream…), say "reuse, do not
   recreate", and name **the gap this feature closes**.

7. **◆ The ask — numbered, concrete behaviours.** Enumerate what the feature must do. Two sub-rules:
   - **★ Mark the one that matters most.** Star the behaviour the user most cares about or that is
     most often got wrong, and **require a deterministic test for it**.
   - **Inline the known pitfalls.** Drop in the one-line gotchas you already know apply, so the new
     session does not re-step them.

8. **◆ Upstream research directive — implementation AND issues.** Name the specific upstream files
   to read (`ollama/server/sched.go`, `llama.cpp/tools/server/README.md`…) **and** require an issue
   search on the topic, sorted by reactions, reading failures rather than feature requests. This is
   the step most often skipped and the one that has paid off every time. Require that a resulting
   DO/DON'T cite its issue number.

9. **○ Design landing.** Where it maps in this architecture: Abstractions contract / Core
   orchestration / a backend / the Server. Frame as **candidate direction**, decided after research.

10. **○ Forks with leanings.** The load-bearing choices, each with a candidate recommendation — but
    the decision is the new session's to make after research.

11. **◆ Deliverables + gates.** Expected outputs: `src` + tests + **bilingual `website/` pages** +
    pitfalls entries + an ADR if the decision is load-bearing. Gate: format + build 0/0 + tests +
    `npm run build` when the site changed, and a browser check if the change is interactive.

12. **○ Design-justification reminder.** For a feature that adds configuration surface, options or
    aliases, say explicitly: 完成前逐项自问「删掉它会坏什么」，该删就删。

## Skeleton

```
开始 Rodel.Inference 新功能：**<X>**（<一句话本体>；区别于已完成的 <siblings>）。
照 rodel-inference-startup skill 开局，始终中文回复（术语 English），所有提交物 English；
先报方案再动手，别跳到写代码。

【开局】git fetch origin --prune；开新 worktree C:\Users\zrich\source\repos\Rodel.Inference-<slug>
分支 richasy/<slug>（按功能命名），基于最新 origin/main；所有 grep/view/edit/写文件用该 worktree
绝对路径；并行 worktree <…> 别碰；先跑绿基线（build 0/0 + test <N> 全绿）。
ADR 用占位 NNNN，合并时取 main 当时 max+1（现最高 <NNNN>）。

【地基（X 站在它上面，别重造）】<已落地、要复用的部件> —— 本次要补的缺口是 <gap>。

【诉求】
1. <behaviour>
2. …
★ <最关键的那条> —— 必须写确定性测试。
（已知坑：<one-line pitfall>。）

【调研先行（实现 + issue 两条线）】读 repos\ollama 的 <files>、repos\llama.cpp 的 <files>（实现 +
测试）；**并搜上游 issue**（按 reactions 排序，读失败而非功能请求）——实现告诉你他们怎么做，issue
告诉你他们哪里做错了。综合出我们的方案、列分叉给推荐，报告确认后再写码；DO/DON'T 必须附 issue 链接。

【设计落点（先报方案再动手）】<Abstractions / Core / Runtime / Server 落点，候选方向>。

【分叉（综合后报推荐）】① <fork> 倾向 <候选>；② …（决定权交给调研后报告）。

【交付 + 门禁】src + tests + website 中英双语页面 + pitfalls + 必要时 ADR；
门禁 format + build 0/0 + test + （改了站点则）npm run build + 交互改动过浏览器。
完成前逐项自问「删掉它会坏什么」，该删就删。
```

## Delivery

Write the kickoff to a backup file under the session folder, then put it on the clipboard and show
the user the text so it can be reviewed before pasting:

```powershell
$text = [System.IO.File]::ReadAllText($kickPath, [System.Text.Encoding]::UTF8)
Set-Clipboard -Value $text
(Get-Clipboard -Raw).Length
```

If a worktree or branch was created in this session while drafting, remove it so the new session's
worktree name does not collide:

```powershell
git worktree remove <path> --force
git branch -D richasy/<slug>
git worktree prune
```

## DO / DON'T

- **DO** give a map, the open forks and your leanings; **DON'T** pre-bake verified findings or
  resolved signatures — the next session researches from scratch. If you explored while drafting,
  drop those conclusions.
- **DO** write the kickoff in **Chinese**; **DON'T** apply the English-only artifact rule — this is
  a throwaway prompt, not a committed artifact.
- **DO** require **both** research surfaces: the upstream implementation and its issue tracker;
  **DON'T** reduce it to "read ollama's code" — the failures live in the issues.
- **DO** star the behaviour that matters most and demand a deterministic test for it; **DON'T** bury
  it in a flat list.
- **DO** state the worktree mode explicitly, plus absolute-path and sibling-worktree discipline;
  **DON'T** omit them — a relative path silently edits the `main` checkout.
- **DO** include the current test count and highest ADR number; **DON'T** make the new session guess
  what "green" looks like.
- **DO** point at `rodel-inference-startup` for the full checklist; **DON'T** re-derive it — restate
  only the feature-specific parts.
- **DON'T** start implementing the feature in this session. The kickoff hands it to a new one.
