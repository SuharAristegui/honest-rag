import pytest

from honest_rag.documents import load_folder, pack_paragraphs, split_sections, split_sentences


def test_markdown_headings_become_a_path():
    text = "# Guide\nIntro\n## Install\nRun it\n# FAQ\nMore"
    assert split_sections(text) == [("Guide", "Intro"), ("Guide > Install", "Run it"), ("FAQ", "More")]


def test_rst_heading_levels_follow_order_of_appearance():
    text = "Title\n=====\nA\n\nSub\n---\nB\n\nNext\n====\nC"
    assert [place for place, _ in split_sections(text)] == ["Title", "Title > Sub", "Next"]


def test_hash_inside_a_code_block_is_not_a_heading():
    text = "# Guide\n```\n# a comment\n```\nEnd"
    assert [place for place, _ in split_sections(text)] == ["Guide"]


def test_no_words_are_lost_or_repeated_when_packing():
    text = "\n\n".join(f"Paragraph {i} " + "word " * (i * 13) + "end." for i in range(30))
    chunks = pack_paragraphs(text, max_words=100)
    assert " ".join(chunks).split() == text.split()
    assert max(len(c.split()) for c in chunks) <= 100


def test_a_sentence_longer_than_the_limit_is_cut():
    assert [len(c.split()) for c in pack_paragraphs("word " * 250, max_words=100)] == [100, 100, 50]


def test_sentences_do_not_split_decimals():
    assert split_sentences("It costs 3.5 euros. That is fine.") == ["It costs 3.5 euros.", "That is fine."]


def test_folder_errors_are_clear(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_folder(tmp_path / "missing")
    with pytest.raises(ValueError, match="No text"):
        load_folder(tmp_path)


def test_pdf_pages_are_cited(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(tmp_path / "report.pdf") as pdf:
        for text in ("First page", "Second page"):
            figure = plt.figure()
            figure.text(0.1, 0.5, text)
            pdf.savefig(figure)
            plt.close(figure)
    passages = load_folder(tmp_path)
    assert [p.citation for p in passages] == ["report.pdf, page 1", "report.pdf, page 2"]
    assert "Second" in passages[1].text
