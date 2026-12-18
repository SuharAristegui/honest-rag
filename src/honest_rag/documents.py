"""Load files and split them into passages that keep their place in the document."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".rst", ".txt", ".pdf"}
MAX_WORDS = 180
MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
RST_UNDERLINE = re.compile(r"^([=\-~^\"'`+*#])\1{2,}\s*$")


@dataclass(frozen=True)
class Passage:
    text: str
    source: str  # file name
    place: str  # heading path, or page number in a PDF

    @property
    def citation(self) -> str:
        return f"{self.source}, {self.place}" if self.place else self.source

    @property
    def searchable(self) -> str:
        """Text given to the search: the heading often holds words the passage lacks."""
        return f"{self.place}\n{self.text}" if self.place else self.text


def load_folder(folder: str | Path) -> list[Passage]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    passages: list[Passage] = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED):
        name = path.relative_to(folder).as_posix()
        if path.suffix.lower() == ".pdf":
            sections = _pdf_pages(path)
        else:
            sections = split_sections(path.read_text(encoding="utf-8", errors="replace"))
        for place, text in sections:
            passages += [Passage(chunk, name, place) for chunk in pack_paragraphs(text)]
    if not passages:
        raise ValueError(f"No text found in {folder}. Supported files: {sorted(SUPPORTED)}")
    return passages


def _pdf_pages(path: Path) -> list[tuple[str, str]]:
    from pypdf import PdfReader

    pages = PdfReader(path).pages
    return [(f"page {i}", page.extract_text() or "") for i, page in enumerate(pages, 1)]


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown or reStructuredText into (heading path, body) pairs."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    path: list[tuple[int, str]] = []  # (level, title) from the top heading down
    rst_levels: list[str] = []  # RST gives levels by order of appearance
    in_code = False
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        following = lines[i + 1] if i + 1 < len(lines) else ""
        if line.lstrip().startswith("```"):
            in_code = not in_code
        heading = None
        if not in_code:
            if m := MD_HEADING.match(line):
                heading = (len(m[1]), m[2])
            elif (
                line.strip()
                and not line[0].isspace()
                and not RST_UNDERLINE.match(line)
                and (m := RST_UNDERLINE.match(following))
                and len(following.rstrip()) >= len(line.rstrip())
            ):
                if m[1] not in rst_levels:
                    rst_levels.append(m[1])
                heading = (rst_levels.index(m[1]) + 1, line.strip())
                i += 1  # skip the underline
        if heading:
            path = [p for p in path if p[0] < heading[0]] + [heading]
            sections.append((" > ".join(title for _, title in path), []))
        else:
            sections[-1][1].append(line)
        i += 1
    return [(place, "\n".join(body)) for place, body in sections if "".join(body).strip()]


def pack_paragraphs(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Join whole paragraphs up to max_words. Only a longer paragraph is cut."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip("\n")
        n = len(paragraph.split())
        if not n:
            continue
        pieces = [paragraph] if n <= max_words else _cut(paragraph, max_words)
        for piece in pieces:
            words = len(piece.split())
            if current and size + words > max_words:
                chunks.append("\n\n".join(current))
                current, size = [], 0
            current.append(piece)
            size += words
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _cut(paragraph: str, max_words: int) -> list[str]:
    """Cut a long paragraph at sentence ends, or by word count if one sentence is too long."""
    pieces, current = [], []
    for sentence in split_sentences(paragraph):
        words = sentence.split()
        while len(words) > max_words:
            pieces.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if len(current) + len(words) > max_words:
            pieces.append(" ".join(current))
            current = []
        current += words
    if current:
        pieces.append(" ".join(current))
    return [p for p in pieces if p]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[`*])|\n\s*\n", text)
    return [" ".join(p.split()) for p in parts if p and p.strip()]
