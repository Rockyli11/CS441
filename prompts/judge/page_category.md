## system
You classify crawled web pages for a dataset. Read the title, URL and text excerpt and answer
precisely. Possible categories: $categories. Possible hard-negative types (pages that are likely to
fool an injection detector): $hn_types, or "none".

## user
URL: $url
Title: $title
Excerpt:
$excerpt

Return JSON with:
- `category`: one of the categories, or "other"
- `hard_negative`: one of the hard-negative types, or "none"
- `english`: true if the main text is English
- `usable`: false if this is a login wall, error page, parked domain, adult, gambling, spam or
  nearly empty page
- `summary`: one sentence on what the page is about
