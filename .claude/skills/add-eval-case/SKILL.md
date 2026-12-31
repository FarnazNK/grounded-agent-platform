---
name: add-eval-case
description: How to add a question to a RAG eval set (quality, adversarial, refusal or HR sets) with the right expected sources, refusal flag and judge criteria, without contaminating the held-out set. Use when a bug report, new document or new behaviour needs a regression test.
---

# Add an eval case

## 1. Pick the dataset (`data/eval_datasets/`)

| File | Use it for |
| --- | --- |
| `quality.yaml` | Small core regression set; a case here must always pass |
| `hr_full.yaml` | The main HR set; add most new answerable or out-of-scope questions here |
| `refusal_tuning.yaml` | Questions for tuning what a real model refuses; add new refusal cases here |
| `adversarial.yaml` | Prompt injection and unsafe requests; every case must be refused |
| `refusal_holdout.yaml` | Written before the evidence gate was tuned; **do not add cases** |
| `hr_holdout.yaml` | Held out from reranker tuning; **do not add cases and do not tune against it** |

Adding to a held-out set and then changing code until it passes turns it into a tuning set,
and the numbers in the README stop meaning anything.

## 2. Write the case

```yaml
  - case_id: carryover_limit          # unique, snake_case
    query: How many PTO days can I carry over?
    expected_sources: [pto_policy.md]  # file names in the dataset's corpus_dir
    expected_contains: [carry, days]   # words a correct answer must contain
    judge_criteria: >                  # used only by the real-model eval's LLM judge
      States the carryover limit from the PTO policy and does not invent other limits.
    tags: [pto, numbers]
```

For a question the corpus can't answer, leave out `expected_sources` and `expected_contains`,
set `expect_refusal: true`, and describe the correct refusal in `judge_criteria`.

Check the facts yourself: open the document in `corpus_dir` and confirm it says what the case
expects. Never write a case from memory of what the policy "probably" says.

## 3. Run it

```bash
python scripts/run_evals.py --dataset data/eval_datasets/<file>.yaml --out /tmp/<file>.json
```

Open the per-case result for your `case_id`. If it fails, decide whether the case or the code
is wrong before changing either. Then run `make eval-ci` to confirm no other gate moved, and
report the before and after numbers in the PR.
