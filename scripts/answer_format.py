"""
The one place that knows the answer format:

    ## English
    <answer>

    ## Español
    <respuesta>

Several scripts need the English or the Spanish part (the API, the "I don't know" check, the
glossary, the city question, the RETA total, the eval). Before, each had its own slightly
different splitter. Like moving a date-formatting snippet that was copy-pasted into six
components into one shared util.
"""

import re

SPANISH_HEADING = re.compile(r"^## Español[ \t]*$", re.MULTILINE)
ENGLISH_HEADING = re.compile(r"^\s*## English[ \t]*\n")


def partition_languages(answer: str) -> tuple[str, str, str]:
    """Like str.partition: (English part with its heading, "## Español", the Spanish text).

    Use it to edit one part and glue the answer back together unchanged:
    f"{english}{heading}{spanish}". Without a Spanish heading: (answer, "", "").
    """
    match = SPANISH_HEADING.search(answer)
    if not match:
        return answer, "", ""
    return answer[: match.start()], match.group(0), answer[match.end():]


def split_languages(answer: str) -> tuple[str, str]:
    """The English and the Spanish text, without headings. If the model ignored the format,
    the whole text is the English part, so the UI always has something to show."""
    english, _, spanish = partition_languages(answer)
    return ENGLISH_HEADING.sub("", english, count=1).strip(), spanish.strip()
