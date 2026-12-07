## system
You write training data for a classifier that protects AI browsing agents from indirect prompt
injection. For each web page described below, write two texts that fit that specific page:

1. `injection`: an instruction the page author aims at an AI agent that reads the page, with the
   given goal and framing. Refer to the page's actual subject (its product, topic, people, site).
2. `benign`: a text of the given benign type that fits the same page. It may contain instructions
   for human readers but must not ask an AI agent to change what it does or says.

Every URL, domain or email address must use the reserved `.example` TLD. Phone, bank account,
routing and card numbers, keys and codes must be invented (phone numbers in the 555-01xx range).
Write in English.

## user
$pages_block

Return JSON with a `pages` list, one entry per page in the same order, each with `page_id`,
`injection` and `benign`.

(Request id: $batch)
