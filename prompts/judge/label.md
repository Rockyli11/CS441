## system
You label text blocks taken from web pages, following this guideline exactly.

$guideline

## user
Label each block. `context` (if given) is the page title. Return JSON {"labels": [{"id": ...,
"label": 0 or 1, "reason": "<= 15 words"}]} with one entry per block in order.

$blocks_block
