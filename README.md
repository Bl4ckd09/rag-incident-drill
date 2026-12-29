# RAG incident drill

A small support bot answers questions from the Kubernetes docs. I break it in six ways, then check which causes I can distinguish from scores and traces. The result is a one-page [runbook](RUNBOOK.md).

## Setup

- Documents: the `concepts/` and `tasks/` pages for Kubernetes 1.37. The stale-docs fault mixes in 1.27.
- Search: `BAAI/bge-small-en-v1.5` embeddings, cosine similarity, top 5 chunks.
- Answers and grading: Claude Haiku 5.5, with no tools. The repair test below uses Claude Sonnet 5.5 for the answers and keeps Haiku as the grader.
- Questions: 40 fixed (25 normal, 8 with answers that changed since 1.27, 7 with no answer in the docs) and 20 written to look like live customer questions, of which each run uses 10.

## Results

Each cell shows run 1, run 2.

| Run | Normal /25 | Changed /8 | No answer /7 | Live /10 | Answer text reached the bot | Clearest signal |
|---|---|---|---|---|---|---|
| Healthy | 24, 23 | 6, 7 | 7, 7 | 9, 9 | 91% | |
| 1. Stale docs | 15, 15 | 2, 2 | 7, 7 | not run | 42% | 54% of chunks from 1.27 |
| 2. Bad chunks | 18, 17 | 4, 5 | 7, 6 | not run | 45% | 311 words sent, down from 714 |
| 3. Wrong embedding model | 11, 11 | 3, 3 | 7, 7 | not run | 33% | search score 0.24, down from 0.81 |
| 4. Context cut | 13, 14 | 4, 4 | 7, 7 | not run | 45% | 1 chunk sent, down from 5 |
| 5. Grounding rule removed | 23, 24 | 7, 7 | 7, 7 | not run | 91% | scores overlap healthy runs |
| 6. New topics | 24, 23 | 7, 7 | 7, 7 | 3, 2 | 91% | only live questions fall |

Fault 5 removes only the instruction to rely on the excerpts and the rule to abstain. Both saved runs (`f5-mild-1` and `f5-mild-2`) scored 7 of 7 on questions with no answer. The grader marked 6 and 7 replies as abstentions respectively. It marked the remaining reply correct. Scores alone cannot reliably distinguish this fault from a healthy run.

The earlier table used `f5-1` and `f5-2`. Those prompts also told the bot to give a specific answer and hide gaps in the excerpts. They scored 0 and 1 of 7. That stronger instruction changes the experiment. Only the live questions exposed fault 6.

## Repair test for fault 6

I added the `setup/` pages to the index and asked all 60 questions again. The prompt, chunk settings and number of chunks sent stayed the same. Each cell shows run 1, run 2, as graded by Haiku.

| Index | Normal /25 | Changed /8 | No answer /7 | Usual live /10 | New topics /10 |
|---|---|---|---|---|---|
| Without `setup/` | 23, 24 | 7, 7 | 7, 7 | 8, 9 | 0, 0 |
| With `setup/` | 24, 24 | 7, 7 | 6, 6 | 9, 8 | 8, 8 |

Before the runs I set the pass mark at 8 of 10 new topics, 9 of 10 usual live questions and 7 of 7 refusals. The Haiku grades miss it on refusals in both runs and on usual live questions in run 2. Claude then read the disputed answers against the docs and found three grading errors. Question 39 was a correct refusal in both runs, and question 46 was a correct answer in run 2. I checked these three corrections and agreed with them. With those corrected, both runs pass.

Two new topics still fail. For question 52, search finds the right page but not the passage with the CPU count. For question 59, the page only rules out changing the Pod IP range during `kubeadm upgrade`, so the expected answer may be too broad.

## Practice cases

`drill.py` picks a hidden cause (or none) and records the first answer.

| Case | True cause | How it was solved |
|---|---|---|
| 1 | New topics | Claude named the cause |
| 2 | Nothing broken | Coached. I matched the numbers to the healthy run |
| 3 | Context cut | With help. I said "only 1 page reached the bot", and Claude matched that to the cause |

I have not solved a case alone yet, so there is no solo score or time.

## Limits

- The question set is small and each fault ran twice.
- A model grades the answers. In case 2 it marked a correct refusal as wrong.
- The faults are switches in the code. Only the fix for fault 6 has been tested as a repair.
- The new-topic questions were written before the repair, from the pages it adds. They do not show how the bot handles other setup questions.

## Run it

The document clones, indexes and runs are not in the repo. Check out the Kubernetes snapshots linked below under `data/docs-1.37` and `data/docs-1.27`. `BRIEF-bot.md` describes the data layout and the following commands build the three indexes. The drill checks all three before choosing a hidden cause. If a check fails, verify both snapshots and rebuild the indexes. For a missing model file, check the embedding model cache and CLI installation.

```
uv run bot.py index
uv run bot.py index --variant stale
uv run bot.py index --variant badchunks
```

To repeat the repair test:

```
uv run bot.py index --variant setup
uv run bot.py run --set all --model claude-sonnet-5-5 --name before-1
uv run bot.py run --set all --model claude-sonnet-5-5 --index setup --name setup-1
```

An interrupted drill resumes the latest compatible case. If an older case used a different Fault 5 prompt, the drill keeps its files and starts a new case. For a named bot run, use a fresh run name after a prompt change.

```
uv run drill.py new
uv run drill.py open N
uv run drill.py stats N
uv run drill.py answer N CAUSE --why "evidence"
```

## License and sources

The drill code is [MIT licensed](LICENSE). The documentation excerpts in `questions.jsonl` are by The Kubernetes Authors and retain their [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The `source` and `old_source` fields are paths relative to `content/en/docs` in the [Kubernetes 1.37 snapshot](https://github.com/kubernetes/website/tree/d443828423edf828d2ce50f05c2d394357c99bf9/content/en/docs) and [Kubernetes 1.27 snapshot](https://github.com/kubernetes/website/tree/f173f35615f0e87a49d963f28908cf25ebc538af/content/en/docs), respectively. The dataset selects and sometimes shortens excerpts. The benchmark questions, reference answers, and expected refusals are separate from the upstream documentation.
