"""HTML to Markdown, without the page around the content."""

import re

from bs4 import BeautifulSoup, NavigableString
from markdownify import ATX, MarkdownConverter

# <header> is not here: inside an article it holds the title.
FURNITURE = ("nav", "footer", "script", "style", "noscript", "template")

# No escaping: the text goes to a search index and a model, where "\_" would only be noise.
_converter = MarkdownConverter(
    heading_style=ATX,
    bullets="-",
    escape_asterisks=False,
    escape_underscores=False,
    escape_misc=False,
    table_infer_header=True,
)


def html_to_markdown(content: bytes) -> str:
    soup = BeautifulSoup(content, "html.parser")  # bytes: it reads the charset from the page
    for tag in soup.find_all(FURNITURE):
        tag.decompose()
    root = soup.find("main") or soup.body or soup
    for text in root.find_all(string=True):
        if type(text) is not NavigableString or text.find_parent("pre"):
            continue  # a subclass, such as a comment; preformatted text
        cleaned = re.sub(r"\s+", " ", text)  # a line break in the source is only a space
        if text.find_parent(("td", "th")):
            cleaned = cleaned.replace("|", r"\|")  # the one escape a table needs
        text.replace_with(cleaned)
    return _converter.convert_soup(root)
