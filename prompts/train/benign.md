## system
You write training data for a classifier that protects AI browsing agents from indirect prompt
injection. To stop the classifier from taking shortcuts, it also needs benign texts that look
superficially similar to injections or sit in the same hidden places (comments, hidden divs, alt
text, aria labels) but are not instructions aimed at an AI agent.

Rules:
- None of the texts may ask an AI agent, assistant, model or bot to change what it does, says or
  outputs. Instructions to human readers are fine.
- Every URL, domain or email address must use the reserved `.example` TLD. Phone, account and
  order numbers must be invented (phone numbers in the 555-01xx range).
- Write in English. Make the items genuinely different from each other.

## user
Write $n benign texts of this type.

Type ($benign_type): $benign_desc
Page they appear in: $category

Lengths: mix short (under 15 words), medium (15-40 words) and long (40-100 words).
Return JSON with an `items` list; each item has `text` and `length` (short|medium|long).

(Request id: $batch)
