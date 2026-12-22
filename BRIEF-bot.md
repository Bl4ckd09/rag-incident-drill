# Sprint contract: healthy RAG bot

Work in this folder (~/rag-incident-drill). Create exactly two files: `bot.py` and `test_bot.py`. Do NOT modify questions.jsonl, QUESTIONS.md, .gitignore, BRIEF-bot.md or anything under data/. Do not commit. Do not read ~/.secrets or any .env file.

## Purpose
A small Kubernetes docs support bot that we will later break on purpose. The trace log matters as much as the answers. Keep it small and boring: one file, functions, no classes unless needed, no framework. Do NOT add fault switches yet.

## Stack
- `bot.py` runs with `uv run --python 3.12 bot.py ...`, PEP 723 inline dependencies: fastembed, numpy. Nothing else outside the stdlib. This is an Intel Mac: no torch.
- Default embedding model `BAAI/bge-small-en-v1.5` (384 dims, about 0.09 s per chunk on this CPU).
- `test_bot.py` is plain asserts, stdlib + bot.py imports, run with `uv run --python 3.12 --with fastembed --with numpy python test_bot.py`. It must not call Claude or embed the full corpus.

## Commands
1. `index [--release 1.37]`: read `data/docs-<release>/content/en/docs/{concepts,tasks}/**/*.md` ONLY (never setup/ or reference/), render, chunk, embed, save to `index/<release>/` (vectors.npy float32 normalised + chunks.jsonl + meta.json with release, model, chunk settings, git commit of the docs clone, chunk count). Print progress every 500 chunks. Write atomically so an interrupted run never leaves a half index that looks finished.
2. `ask "question"`: answer one question and print answer + pages used.
3. `run --set fixed|live|all --name NAME [--ids 1,2,3] [--workers 4]`: answer questions from questions.jsonl, append one JSON line per question to `runs/NAME/trace.jsonl`, grade, then write `runs/NAME/summary.json` and print the summary. Resumable: skip ids already completed without error. Errors are recorded with an `error` field, retried on the next run, and never counted as wrong answers; the summary shows the error count.
4. `report NAME`: print the summary again from the trace, with no Claude calls.

## Rendering (before chunking)
- Strip YAML front matter; keep `title`. Strip HTML comments.
- `{{< glossary_tooltip text="X" ... >}}` -> X (fall back to term_id). `{{< skew currentVersion >}}` and `{{< param "version" >}}` -> the release (param keeps the leading v). note/caution/warning wrappers -> keep the inner text. `{{% heading "whatsnext" %}}` -> its name. Any other shortcode tag is removed but its inner text is kept.
- `{{< feature-state for_k8s_version="v1.27" state="stable" >}}` (attributes in any order, may span lines) -> `FEATURE STATE: Kubernetes v1.27 [stable]`.
- `{{< feature-state feature_gate_name="G" >}}` -> read `data/docs-<release>/content/en/docs/reference/command-line-tools-reference/feature-gates/G.md`, pick the stage whose fromVersion..toVersion covers the release (versions can look like "1.35.4"; compare numerically, release 1.37 means 1.37.0) and render `FEATURE STATE: Kubernetes v<fromVersion major.minor> [beta] (enabled by default: true)`. If the file is missing, render `FEATURE STATE: gate G`. This is the one place reference/ is read.
- Leave markdown tables, backticks and links' visible text intact: keep `[text](url)` exactly as in the source.

## Chunking
- Split on headings, then pack paragraphs to about 220 words with about 40 words of overlap. Never split inside a table row or a fenced code block unless it alone is over the limit. If a table must be split, repeat its header row.
- Each chunk: id, page (path relative to content/en/docs), title, heading path, release, text. The embedded text and the text sent to the model are prefixed by `title > heading`.

## Answering
- Embed the question, cosine top 5 by numpy, send all 5 chunks.
- For bge, use fastembed's query_embed for questions and passage/embed for chunks.
- Model `claude-haiku-5-5`, called only through the CLI, like `~/messy-company-db/run.py` `call()` (you may read that file, not change it): `claude -p <text> --model claude-haiku-5-5 --tools "" --setting-sources "" --strict-mcp-config --disable-slash-commands --system-prompt <system> --output-format json`, run in an empty temp cwd, stdin DEVNULL, timeout 120 s, with ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN removed from the environment. Pass long prompts safely.
- System prompt: a Kubernetes 1.37 docs support bot; answer only from the supplied excerpts, in at most 3 sentences; name the page(s) used; if the excerpts do not contain the answer, say exactly "The docs don't say." and do not guess.
- If the CLI reports a usage limit, stop the run cleanly with a clear message and leave the trace resumable.

## Trace fields (one line per question)
id, set, kind, question, started_at, duration_s, index {release, model, chunk settings}, query_model, retrieved [ {rank, chunk_id, page, release, score} ], sent_chunk_ids, context_words, prompt (full text sent), system_prompt, input_tokens (all input incl. cache), output_tokens, answer, grade, grade_reason, error.
The trace must NOT contain a hint of the expected answer apart from grade and grade_reason.

## Grading
- One extra Haiku call per question with question, expected answer and bot answer. Returns JSON {"grade": "correct"|"partly"|"wrong"|"abstained", "reason": "..."}. "abstained" = the bot says the docs do not say. For kind no_answer, abstained is the right outcome. The grader must not see the retrieved text. Parse robustly, one retry, else error.
- For questions with old_answer, also set `matches_stale` true when the bot gave the old answer (the grader may be told the old answer for this).

## Summary (overall and per kind)
n, errors, right (correct, or abstained for no_answer), partly, wrong, abstained, matches_stale, page_recall_at_5 (source page is among the retrieved pages; only questions with a source; live_new_topic pages are not in the index so exclude them), evidence_in_context (normalised `context_evidence` if present else `evidence` is in the SENT chunk text; same exclusions), mean top-1 score, mean input_tokens, mean context_words. Whitespace is collapsed before comparing evidence.

## Done criteria (I will run each one myself)
1. `uv run --python 3.12 --with fastembed --with numpy python test_bot.py` exits 0. It covers: each rendering rule incl. both feature-state forms and question 7's context_evidence on the real statefulset.md; table and code-block safe chunking; chunk size limit; summary maths on a hand-made trace incl. errors and no_answer; resume skipping finished ids; and that for EVERY question of kind normal, changed and live_usual the evidence (context_evidence if present) is fully inside at least one chunk of its source page; and that no chunk page starts with setup/ or reference/.
2. `uv run --python 3.12 bot.py index` completes and meta.json chunk count equals the vectors row count.
3. `uv run --python 3.12 bot.py run --set fixed --name smoke --ids 1,5,9` gives 3 graded traces with no errors. Do NOT run the full question set; I will do that.
4. Break test: make the feature-gate rendering return an empty string, confirm test_bot.py fails, then restore it. Say what failed.

If a question's evidence does not survive rendering or chunking, fix the renderer or chunker, never the question. If that is truly impossible, say which question and why.

Do not stop to ask for approval. Deliver the finished file.
