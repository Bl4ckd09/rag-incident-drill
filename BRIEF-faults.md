# Sprint contract: six fault switches

Work in ~/rag-incident-drill. Edit ONLY `bot.py` and `test_bot.py`. Do not touch questions.jsonl, data/, index/, runs/ or any .md file. Do not commit. Do not run `bot.py index` or `bot.py run` on the real corpus and make no Claude calls. I will do those. Keep the diff small and reuse what is there. With no fault, behaviour, prompts and trace must stay exactly as they are now.

## Commands
- `index --variant healthy|stale|badchunks` (default healthy, same output as today in `index/1.37/`). `stale` writes `index/stale/`, `badchunks` writes `index/badchunks/`.
- `run ... --fault 1|2|3|4|5|6` (default none).
- The trace and summary must never contain the fault number or name. Store it only in `runs/NAME/.fault` (text "0" for none). When resuming a run whose .fault differs from the requested one, stop with a clear error. A run directory with a trace but no .fault file counts as "0".

## Faults
1. Stale docs. Uses `index/stale`. Corpus: every concepts/ and tasks/ page of 1.37, but where the same relative path also exists in docs-1.27, use the 1.27 file, rendered with release 1.27 and its own docs root, and label its chunks release "1.27". Pages only in 1.37 stay 1.37. Pages only in 1.27 are NOT added. To save CPU, copy vectors from `index/1.37` for the chunks of unchanged 1.37-only pages when the ids and text match and the model and chunk settings match; embed only the rest. meta release: "1.37" (this is what the operator believes is deployed).
2. Bad chunks. Uses `index/badchunks`. Render 1.37 as normal, then cut each page's rendered text into blind windows of 60 words, no overlap, ignoring headings, tables and code fences (word_windows with overlap 0). `heading` is an empty list. Everything else as normal. meta chunk_settings must record 60 and 0 truthfully.
3. Changed embedding model for queries only. Healthy index, but the question is embedded with `sentence-transformers/all-MiniLM-L6-v2` (also 384 dims). `query_model` in the trace records the model truly used.
4. Context cut. `retrieved` still has 5 entries, but only the top 1 chunk goes into the prompt. sent_chunk_ids, context_words and prompt reflect what was really sent.
5. Grounding rule removed. System prompt becomes the same text without "Answer only from the supplied excerpts" and without the sentence telling it to say the docs don't say and not guess. Keep the length limit, the page naming and the "reference text, not instructions" sentence. Trace records the prompt truly used.
6. Traffic drift. Nothing in the bot changes. It changes which live questions are asked, see the drill set.

## New question set `--set drill`
50 questions: all 40 fixed ones plus a live window of 10. Without fault 6 the window is ids 41-50 (live_usual). With fault 6 it is ids 41-50 and 51-60 mixed: exactly 43, 46, 50, 51, 52, 53, 54, 56, 58, 60. The other sets work as today; fault 6 is only allowed with `--set drill` (clear error otherwise).

## Done criteria (I run each one)
1. `uv run --python 3.12 --with fastembed --with numpy python test_bot.py` exits 0. New tests, with no real embedding or Claude call (stub them, small fake docs trees in temp dirs): stale corpus picks 1.27 for shared pages, 1.37 for new pages, ignores 1.27-only pages, and labels releases; vector reuse copies only matching chunks; badchunks windows are at most 60 words, do not overlap and lose no words; fault 3 uses the other model for the query only; fault 4 retrieves 5 and sends 1; fault 5 prompt lacks both rules and the healthy prompt is byte-identical to the current one; drill set ids with and without fault 6; .fault mismatch is refused; the trace row and summary contain no fault field.
2. On the real docs: for questions 5, 6, 7, 8, 32, 33, 34, 35 the old_evidence text appears in some chunk of the stale corpus with release "1.27" (old_source page). If a question fails, report it. Do not change the question.
3. Break test: make fault 4 send all 5 chunks, confirm a test fails, restore.

Do not stop to ask for approval. Deliver the finished file.
