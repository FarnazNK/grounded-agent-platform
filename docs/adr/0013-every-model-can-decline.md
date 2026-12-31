# ADR 0013: Every remote model can decline

## Context

ADR 0012 let the Workers AI provider reply `NOT_IN_DOCUMENTS`, which code turns into the standard
refusal. The LangChain providers (Anthropic, OpenAI and compatible servers) were only asked to
"say so". A model that did was still reported as having answered, and one that did not could answer
from its own knowledge. With `qwen2.5:7b`, code refused 6 of 9 unsupported held-out questions.

## Decision

1. All remote providers share one set of answer rules (`ANSWER_RULES`), including the marker.
2. `LangChainLLMProvider.answer_question` drops everything around the marker and returns a refusal.
   Reranking, grading and extraction prompts are not affected.
3. New refusal questions go to `refusal_tuning.yaml`. The held-out sets are run once per change.
4. The free `ollama` option of the model-eval workflow is the default way to measure this.

## Consequences

- Unsupported held-out questions refused: 6 of 9 before, 9 of 9 after.
- Supported held-out questions refused: 0 of 43 before, 3 of 43 after. In two of them, search had
  missed the document. We prefer a refusal to a guess.
- The model can still give a wrong answer with a valid citation. See
  [real-model evaluation](../real-model-evaluation.md).
