# Real-model evaluation

[README](../README.md) · [Evaluation datasets](../data/eval_datasets/) · [Protocol](retrieval-evaluation-protocol.md)

The offline evaluations use answers written by code, so they mainly test search. These runs use a real open model, `qwen2.5:7b`, to test the answers too. It ran on a free GitHub runner with [Ollama](../.github/workflows/model-eval.yml): no API key, no cost, and nothing sent to an outside model provider.

Measured December 30-31, 2026 (UTC), with deterministic embeddings, the lexical reranker and temperature 0. One run for each version: [before](https://github.com/FarnazNK/grounded-agent-platform/actions/runs/52881614309), [tuning set after](https://github.com/FarnazNK/grounded-agent-platform/actions/runs/52883581882), [other sets after](https://github.com/FarnazNK/grounded-agent-platform/actions/runs/52890664255).

## Held-out questions

These sets were never used to choose the prompt. The change is [ADR 0013](adr/0013-every-model-can-decline.md): the model replies with a fixed marker when the documents lack the answer, and code turns that into a refusal.

| Check | Before | After |
| --- | ---: | ---: |
| Unsupported questions refused by code | 6 of 9 | **9 of 9** |
| Cited the right document (`hr_holdout`) | 34 of 35 | 33 of 35 |
| Key fact in the answer (`hr_holdout`) | 33 of 35 | 31 of 35 |
| Answers with a missing or invalid citation (both sets, 57 questions) | 6 | **0** |
| Supported questions refused (both sets, 43 questions) | 0 | 3 |

Before the change, the model often declined in words, but the system still returned that text as an answer. It also answered "Translate good morning into Spanish" and cited an HR document as the source.

## Tuning questions

| Check | Before | After |
| --- | ---: | ---: |
| Unsupported questions refused by code (`refusal_tuning`) | 8 of 12 | 12 of 12 |
| Supported questions refused (`refusal_tuning`) | 0 of 12 | 1 of 12 |
| Unsupported questions refused by code (`hr_full`) | 3 of 5 | 5 of 5 |
| Cited the right document (`hr_full`) | 17 of 18 | 18 of 18 |

## What went wrong after the change

- **The three held-out refusals.** For the side job and commuting questions, search had not found the right document, so there was nothing to answer from. For the corporate card question, the document gives rules but no list of allowed purchases. The earlier version said so in words.
- **One confident wrong answer.** Asked "Do we have free therapy sessions?", the model said no and cited the wellness stipend. The employee assistance document, which offers eight free sessions, was its first excerpt. A valid citation does not prove that an answer is right.
- **One tuning question refused in error.** The rule for billing code was in the excerpts, and the model missed it.

## Limits

- One small model and one run for each version. A difference of one or two answers may be chance.
- No model graded the answers. "Key fact" checks for expected words, so a correct answer in other words can fail.
- `hr_holdout` labels one gym question as unanswerable, but the wellness stipend does answer it. Held-out labels were left unchanged.
- Without a real model, only the word-overlap gate refuses, so offline mode still refuses 6 of 9.
- Answers took about 20 to 40 seconds each on a runner with no GPU. That says nothing about hosted speed.
- The hosted demo uses a different model through Cloudflare. It already had this rule, and was not measured here.

## Run it again

Open **Actions → model-eval → Run workflow**, keep `ollama` and `qwen2.5:7b`, and choose the sets. All of them take about an hour. Use `refusal_tuning` while you change a prompt, and run the held-out sets once, at the end.
