# ADR 0012: Let the model decline, and enforce it in code

## Context

The evidence gate (`evidence.py`) compares words. It cannot tell that "holiday" means
vacation, or that "salary" in a pension rule does not answer "what is the CEO's salary?".
On 38 everyday questions about the public demo's handbook, a strict gate (0.5) refused 13 of
the 24 the handbook answers. A loose gate lets off-topic questions through to generation.

The Workers AI provider also had no way to say "not found". A reply without a citation was
rejected and replaced by the top passage, which looked like an answer.

## Decision

1. The Workers AI prompt asks for the fixed marker `NOT_IN_DOCUMENTS` when the excerpts do not
   answer the question. Code looks for the marker anywhere in the reply, discards everything
   else, and returns the standard refusal. The model can only make the result stricter.
2. The product's evidence gate still runs first. Citation checks still run on every answer.
3. In the public demo, the model sees anything that passes the normal gate (0.2). Without a
   model there is no such judgement, so a passage is shown only at 0.5 coverage or more.
4. The fixed model is `mistral-small-3.1-24b-instruct`. The previous 'micro' model answered
   "No, you cannot carry over vacation days" while quoting the rule that allows it.

## Consequences

- The larger model uses more of the free daily allowance per question, so the demo's default
  cap is 30 model calls an hour instead of 60.
- A valid citation still does not prove that a sentence is correct.
