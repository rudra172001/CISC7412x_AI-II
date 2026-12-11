import json
import html
from urllib.parse import quote

with open("results.json") as f:
    results = json.load(f)

# group books by category
groups = {}
for r in results:
    groups.setdefault(r["category"], []).append(r)

page = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Book categories</title>
<style>
  body { font-family: sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; }
  summary { font-size: 18px; font-weight: bold; cursor: pointer; padding: 8px 0; }
  li { margin: 4px 0; }
  .lang { color: gray; font-size: 13px; }
</style>
</head>
<body>
<h1>Gutenberg books by category</h1>
"""
page += f"<p>{len(results)} books classified with a local LLM. Click a category to see its books.</p>\n"

for cat in sorted(groups, key=lambda c: len(groups[c]), reverse=True):
    books = groups[cat]
    page += f"<details>\n<summary>{cat} ({len(books)})</summary>\n<ul>\n"
    for b in sorted(books, key=lambda b: b["title"].lower()):
        link = quote(b["path"])
        title = html.escape(b["title"])
        lang = html.escape(b["language"])
        page += f'<li><a href="{link}">{title}</a> <span class="lang">{lang}</span></li>\n'
    page += "</ul>\n</details>\n"

page += "</body>\n</html>\n"

with open("books.html", "w") as f:
    f.write(page)

print("wrote books.html with", len(groups), "categories")