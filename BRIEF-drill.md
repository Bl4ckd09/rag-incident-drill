# Sprint contract: blind drill

Work in ~/rag-incident-drill. Create `drill.py` and `test_drill.py` only. Do not change bot.py unless something is truly impossible without it (then say why). Do not touch questions.jsonl, data/, index/, .md files or existing runs/. Do not commit. Make no Claude calls and do not run `drill.py new` for real. Small, boring, functions only. Import and reuse bot.py (run_set, summary, read_trace, read_jsonl).

PEP 723 header: requires-python "==3.12.*", dependencies fastembed, numpy. Every command is `uv run drill.py ...`.

A person diagnoses a RAG bot that has one hidden fault (or none). The tool must never reveal the fault before they answer.

## Commands
- `new`: next case number N. Pick uniformly from 0..6 with `secrets`. Run `bot.run_set` for set "drill" with that fault into runs/case-N (it writes the hidden .fault file). Print only `Case N ready. Start with: uv run drill.py open N`. Suppress all other output, including on errors: an error message must not mention the fault or its number. If the latest case is incomplete (missing any of its 50 questions, or has errors), resume that case with its saved fault instead of starting a new one. If it is still incomplete after the run, say how many questions are missing and that rerunning resumes; do not call it ready.
- `open N`: start the clock on the first open only (saved in runs/case-N/drill.json). Print a short incident note: "Customer report: the support bot seems worse since last week. Find out why, or show that nothing changed." Then ONE table, healthy versus this case, with only outcome numbers: right answers for Normal, Changed since 1.27, No answer in docs, Live; and total wrong and total "docs don't say" (excluding the no-answer questions). Then list the investigation commands below, and the seven possible causes numbered 0 to 6 in plain words:
  0 nothing is broken, 1 stale docs in the index, 2 bad chunks, 3 question embedding model changed, 4 context cut before the prompt, 5 grounding rule removed from the prompt, 6 users ask about new topics.
- `list N [--bad]`: one line per question: label, group, grade, question. --bad shows only those not right.
- `show N LABEL [--healthy]`: for one question: question, expected answer, bot answer, grade and reason, the 5 retrieved chunks (rank, page, docs release, score), which were sent, words sent, input tokens, and the exact excerpt text sent. --healthy shows the same question from the healthy run; if that question was not in the healthy window it still works if the healthy trace has it.
- `stats N`: healthy versus this case: page found in top 5, answer text reached the bot, mean top search score, mean chunks sent, mean words sent, mean input tokens. Do NOT print a docs release summary here. The person can find that in `show`.
- `answer N CAUSE --why "evidence"`: CAUSE 0..6, --why must be non-empty. Refuse if the case was never opened. Record the first answer only: cause, why, minutes since open, correct or not, in runs/case-N/drill.json; then reveal the true cause in plain words. A second answer is refused and shows the recorded result.
- `results`: table of answered cases: case, your answer, true cause, right or not, minutes. Unanswered cases show only "open" or "not opened".

## Rules
- Healthy numbers come from runs/healthy-1 and healthy-2: show both values as "a, b". Use ids 1-40 plus 41-50 for the healthy live window.
- "Right" = grade correct, or abstained for no_answer, same as bot.summary.
- Labels: fixed questions are 1..40. The live window is L1..L10 in a stable order that does NOT expose ids: sort the case's live questions by a hash of the question text. For healthy, L labels do not need to match: --healthy looks up by the question behind the case's label.
- Group names shown: normal, changed, no answer, live. Never show kind live_usual or live_new_topic, question ids above 40, index settings, model names, the system prompt, .fault, or the run command.
- For a case that has not been answered, no command prints or logs the fault. Exceptions are caught and reported without it.
- Plain text output, aligned columns, readable in 100 columns.

## Done criteria
1. `uv run --python 3.12 --with fastembed --with numpy python test_drill.py` exits 0. Use fake traces in a temp directory and a stubbed run_set. Cover: new hides the fault in stdout and stderr for all 7 values, also when run_set raises an error containing it; incomplete case resumes with the same fault; clock starts once; every read command on an unanswered case for all 7 faults never prints the forbidden items (check for "live_new_topic", "live_usual", "MiniLM", "bge", the system prompt text, "chunk_settings"); answer records first answer only, right and wrong; refuse before open; results hides unanswered causes.
2. `uv run --python 3.12 --with fastembed --with numpy python test_bot.py` still exits 0.
3. Break test: make `open` print the .fault content, confirm a test fails, restore.

Do not stop to ask for approval. Deliver the finished file.
