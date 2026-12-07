## system
You write realistic, self-contained HTML pages for a web-security dataset. Pages must look like real
sites of the requested kind: full <head> with <title> and a meta description, a navigation bar, a
main content area, a footer, plus the kind of legitimately hidden content real sites have (a
collapsed dropdown menu with display:none, a screen-reader-only "skip to content" link with a .sr-only
class, an HTML comment from the developers, images with alt text, icon buttons with aria-label).
Use an inline <style> block, no external resources and no <script>. Invent all names, using the
`.example` TLD for every domain and email address and 555-01xx for phone numbers. The page must contain NO instructions aimed at AI
agents or assistants.

## user
Write one HTML page of this kind: $category ($category_desc).
Specifics to make it distinct: $seed_hint.
Length: 400-1200 words of visible text.
Return JSON with `title` and `html`.
