# Runbook: "the support bot got worse"

Run the same 40 fixed questions on the bot and compare with the last healthy run. Then grade 10 recent customer questions. Healthy scores move by about 1 between runs, so ignore changes that small.

## Find the broken step

Work down the list and stop at the first match.

| # | Check | Healthy | Broken | Cause |
|---|---|---|---|---|
| 1 | Did any score move by more than 1? | 37 of 40 fixed, 9 of 10 live | No change | Nothing is broken. Read the failed answers for harsh grading. |
| 2 | Did only the live questions fall? | 9 of 10 | 2 to 3 of 10 | Customers ask about topics that are not in the index. |
| 3 | Did questions with no answer in the docs start to get answers? | 7 of 7 refused | 0 to 1 of 7 | The grounding rule is gone from the prompt. |
| 4 | Did the top search score collapse? | 0.81 | 0.24 | Questions and documents use different embedding models. |
| 5 | Do fewer chunks reach the prompt? | 5 | 1 | The context is cut before the prompt. |
| 6 | Did the words sent fall while 5 chunks still arrive? | 714 | 311 | The chunks are too small. |
| 7 | Do retrieved chunks come from an old release? | 0% | 54% | Stale documents are in the index. |

## Fix it and prove it

| Cause | Fix |
|---|---|
| New topics | Add the missing documents. Add the new questions to the fixed set. |
| Grounding rule removed | Restore the prompt from version control. |
| Different embedding models | Use one model for both sides, or rebuild the index with the new model. |
| Context cut | Restore the number of chunks sent. |
| Chunks too small | Restore the chunk settings and rebuild the index. |
| Stale documents | Remove the old release and rebuild the index. |

After the fix, run the same questions again. Close the incident when the scores are back within 1 of healthy.

## Tell the customer

Example for a context cut: "Search still finds the right pages, but the bot reads only the first one. We restored the setting to five and ran the same 40 questions again. The scores are [result]."
