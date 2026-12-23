"""
Make sure the English answer explains every official Spanish term the first time it appears.

The prompt already asks the model to write "modelo 149 (the form to opt into the Beckham
regime)", and it mostly does, but a tester still found "Impuesto sobre la Renta de no
Residentes", "modelo 149" and "comunidad autónoma" with no English. A small model follows
a long list of rules only most of the time. So, as with the Social Security totals
(rate_totals.py), the part that must always be right is done in code: after the answer
comes back, we look for each term below in the English part, and if none of its mentions is
followed by an explanation in parentheses, we add ours after the first one.

Frontend analogy: it's like an i18n fallback. The template should render the label, but
if a key is missing at render time, a default fills the gap instead of showing a raw key.

Only the English part is changed: the Spanish part keeps the terms as they are.
"""

import re

from answer_format import partition_languages

# (Spanish term as a regex, short English explanation). Longer terms come first, so
# "Impuesto sobre la Renta de no Residentes" is handled before its short form "IRNR".
# A term with lowercase letters matches in any case ("Modelo 149"), an acronym only in
# capitals (so "iva" inside a Spanish word never matches).
GLOSSARY = [
    (r"Impuesto sobre la Renta de (las )?Personas F[ií]sicas", "personal income tax"),
    (r"Impuesto sobre la Renta de (los )?no Residentes", "non-resident income tax"),
    (r"IRNR", "non-resident income tax"),
    (r"IRPF", "personal income tax"),
    (r"comunidades aut[oó]nomas", "Spain's autonomous regions"),
    (r"comunidad aut[oó]noma", "autonomous region, such as Cataluña or Madrid"),
    (r"escalas? auton[oó]micas?", "the regional part of income tax"),
    (r"escalas? (general )?estatal(es)?", "the state part of income tax"),
    (r"r[ée]gimen especial (de|para) (impatriados|trabajadores desplazados)", "the Beckham regime"),
    (r"modelo 149", "the form to opt into the Beckham regime"),
    (r"modelo 151", "the yearly tax return under the Beckham regime"),
    (r"modelo 130", "the quarterly income tax prepayment form for the self-employed"),
    (r"modelo 303", "the quarterly VAT return"),
    (r"modelo 100", "the yearly income tax return"),
    (r"declaraci[oó]n de la renta", "the yearly income tax return"),
    (r"R[ée]gimen Especial de Trabajadores Aut[oó]nomos", "the Social Security scheme for the self-employed"),
    (r"RETA", "the Social Security scheme for the self-employed"),
    (r"R[ée]gimen General", "the general Social Security scheme for employees"),
    (r"por cuenta ajena", "as an employee"),
    (r"por cuenta propia", "self-employed"),
    (r"convenio para evitar la doble imposici[oó]n", "double taxation treaty"),
    (r"convenio bilateral de Seguridad Social", "Social Security agreement between two countries"),
    (r"tarifa plana", "the reduced flat Social Security fee for new self-employed people"),
    (r"base liquidable", "taxable income after allowances"),
    (r"bases? de cotizaci[oó]n", "the amount Social Security contributions are worked out on"),
    (r"contrato de trabajo", "employment contract"),
    (r"(darse de )?alta en la Seguridad Social", "registration with Social Security"),
    (r"rendimientos del trabajo", "employment income"),
    (r"rendimientos netos", "net income"),
    (r"tabla reducida", "the reduced table, for lower net incomes"),
    (r"tabla general", "the general table"),
    (r"tramos?( \d+)?", "income band"),
    (r"contingencias comunes", "common contingencies: illness, retirement"),
    (r"contingencias profesionales", "work accidents and occupational illness"),
    (r"cese de actividad", "cover if the business stops"),
    (r"formaci[oó]n profesional", "vocational training"),
    (r"mecanismo (de )?equidad intergeneracional", "intergenerational equity mechanism"),
    (r"MEI", "intergenerational equity mechanism"),
    (r"IPREM", "a public income benchmark used for permit requirements"),
    (r"SMI", "the Spanish minimum wage"),
]

# What may sit between a term and its "(...)": closing markdown (**, *, _ or `) and quotes.
_CLOSERS = r"[*_`\"'”’]*"


def _pattern(term: str) -> re.Pattern:
    flags = re.IGNORECASE if any(c.islower() for c in term) else 0
    # (?<![\w-]) / (?![\w-]): whole words only, so "SMI" never matches inside "SMIs" or "ASMI".
    # (?:['’]s)?: "RETA's base" gets "RETA's (...) base", not "RETA (...)'s base".
    return re.compile(rf"(?<![\w-])(?:{term})(?:['’]s)?{_CLOSERS}(?![\w-])", flags)


_TERM_PATTERNS = [(_pattern(term), english) for term, english in GLOSSARY]
_ANY_TERM = re.compile("|".join(f"(?:{term})" for term, _ in GLOSSARY), re.IGNORECASE)


def _inside_parentheses(text: str, position: int) -> bool:
    """Is position inside "( ... )" on its line? Then the term is itself an explanation."""
    line_start = text.rfind("\n", 0, position) + 1
    before = text[line_start:position]
    return before.count("(") > before.count(")")


def _parenthetical_after(text: str, end: int) -> tuple[int, int] | None:
    """The (start, end) of a "( ... )" right after the term, else None. Citations like " [2]" may sit in between."""
    match = re.match(r"(?: ?\[\d+\])* ?\(([^()\n]*)\)", text[end:])
    if not match:
        return None
    return end + match.start(1), end + match.end(1)


def _is_explanation(content: str) -> bool:
    """Does "(content)" explain the term in English, or is it just an acronym like "(IRNR)"?"""
    words = content.strip()
    if not words or re.fullmatch(r"[A-Z0-9 .,/%€-]+", words):
        return False  # "(IRNR)", "(art. 93)", "(31.50%)"-like labels are not an explanation
    return not _ANY_TERM.fullmatch(words)  # "(Impuesto sobre la Renta de no Residentes)" isn't either


def _explained(text: str, match: re.Match) -> bool:
    if _inside_parentheses(text, match.start()):
        return True  # "non-resident income tax (IRNR)": the English came first
    inside = _parenthetical_after(text, match.end())
    return inside is not None and _is_explanation(text[inside[0]:inside[1]])


_URL = re.compile(r"https?://\S+")

# "régimen general" is also an immigration term (régimen general de extranjería, the usual
# permit route), so it is explained as Social Security only with Social Security close by.
_SOCIAL_SECURITY_NEARBY = re.compile(r"Social Security|Seguridad Social|contribut|cotizaci", re.IGNORECASE)
_NEEDS_CONTEXT = {"the general Social Security scheme for employees"}


def _fits_context(text: str, match: re.Match, explanation: str) -> bool:
    if explanation not in _NEEDS_CONTEXT:
        return True
    if re.match(r"\s+de extranjer[ií]a", text[match.end():], re.IGNORECASE):
        return False
    return bool(_SOCIAL_SECURITY_NEARBY.search(text[max(0, match.start() - 200):match.end() + 200]))


def _inside_url(text: str, position: int) -> bool:
    """Is position inside a web address? ".../IRPF.html" must not become ".../IRPF (...).html"."""
    return any(url.start() <= position < url.end() for url in _URL.finditer(text))


def explain_terms(english: str) -> str:
    """Add "(English explanation)" after the first mention of each unexplained Spanish term."""
    for pattern, explanation in _TERM_PATTERNS:
        matches = [m for m in pattern.finditer(english)
                   if not _inside_url(english, m.start()) and _fits_context(english, m, explanation)]
        if not matches or any(_explained(english, m) for m in matches):
            continue
        first = matches[0]
        inside = _parenthetical_after(english, first.end())
        if inside is not None:  # "IRNR (Impuesto ...)" -> "IRNR (Impuesto ..., non-resident income tax)"
            english = f"{english[:inside[1]]}, {explanation}{english[inside[1]:]}"
        else:
            english = f"{english[:first.end()]} ({explanation}){english[first.end():]}"
    return english


def explain_spanish_terms(answer: str) -> str:
    """Apply explain_terms to the "## English" part of an answer; the "## Español" part stays as is."""
    english, sep, spanish = partition_languages(answer)
    return f"{explain_terms(english)}{sep}{spanish}"
