"""Tests for answer_format.py, the one splitter for "## English ... ## Español ..." answers."""

from answer_format import partition_languages, split_languages

ANSWER = "## English\nYou need X [1]\n\n## Español\nNecesitas X [1]"


def test_split_languages():
    assert split_languages(ANSWER) == ("You need X [1]", "Necesitas X [1]")


def test_split_languages_falls_back_to_english():
    assert split_languages("No headings here") == ("No headings here", "")
    assert split_languages("## English\nOnly English") == ("Only English", "")


def test_partition_languages_glues_back_unchanged():
    english, heading, spanish = partition_languages(ANSWER)
    assert heading == "## Español"
    assert f"{english}{heading}{spanish}" == ANSWER


def test_partition_languages_only_splits_on_a_heading_line():
    text = "## English\nThe words ## Español in a sentence\n\n## Español\nTexto"
    english, _, spanish = partition_languages(text)
    assert "in a sentence" in english and spanish == "\nTexto"
