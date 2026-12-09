"""
Add up Social Security rates in code, so the chat model never has to.

Chat models are bad at arithmetic: a tester got the RETA total as 31.50% in one answer and
"31.30% before the MEI" in another, from the same five rates. So instead of asking the
model to add, we read the rates from the hand-saved Seguridad Social pages in data/manual/,
add them with exact decimals here, and paste the result next to the sources. The prompt
then tells the model to copy these lines and never to add up or multiply figures itself.

Frontend analogy: it's a computed value (a selector, or useMemo). You don't ask the
template to work out `price * quantity`; you compute it once in code and the template
just displays it.

The rates are read from the page text, not typed in here, so when the page is updated
(new rates next year) the totals follow. If the wording changes so a rate can't be found,
a calculator returns nothing (and the unit tests fail), rather than a wrong total.
"""

import re
from decimal import ROUND_HALF_UP, Decimal  # exact decimals: 0.1 + 0.2 is 0.3, not 0.30000000000000004
from functools import cache
from pathlib import Path

MANUAL_DIR = Path(__file__).resolve().parent.parent / "data" / "manual"

RETA_SOURCE = "tax-seg-social-reta-cotizacion-2026"
GENERAL_SOURCE = "tax-seg-social-regimen-general-cotizacion-2026"

# English names for the parts of a contribution, shown in parentheses after the Spanish one.
ENGLISH = {
    "contingencias comunes": "common contingencies",
    "contingencias profesionales": "work accidents and occupational illness",
    "cese de actividad": "cessation of activity",
    "formación profesional": "vocational training",
    "mecanismo equidad intergeneracional": "intergenerational equity mechanism, MEI",
    "desempleo": "unemployment",
    "fogasa": "wage guarantee fund",
}


def to_decimal(spanish_number: str) -> Decimal:
    """'1.166,70' (Spanish: dot for thousands, comma for decimals) -> Decimal('1166.70')."""
    return Decimal(spanish_number.replace(".", "").replace(",", "."))


def two_places(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def pct(value: Decimal) -> str:
    return f"{two_places(value)}%"


def euros(value: Decimal) -> str:
    return f"€{two_places(value):,}"


def named(spanish: str) -> str:
    """'Contingencias Comunes' -> 'contingencias comunes (common contingencies)'."""
    key = spanish.strip().lower()
    return f"{key} ({ENGLISH[key]})" if key in ENGLISH else key


def first_band(text: str, table_heading: str) -> tuple[str, Decimal] | None:
    """The first 'Tramo 1 | <income> | <minimum base> | ...' row after a table heading."""
    start = text.find(table_heading)
    if start == -1:
        return None
    row = re.search(r"^Tramo 1 \| ([^|]+) \| ([\d.,]+) \|", text[start:], re.MULTILINE)
    return (row.group(1).strip(), to_decimal(row.group(2))) if row else None


def reta_lines(text: str) -> list[str]:
    """RETA (self-employed): total rate, plus the monthly payment at the lowest minimum bases."""
    parts = re.findall(
        r"^(?:Tipo )?(Contingencias Comunes|Contingencias Profesionales|Cese de Actividad|Formación Profesional"
        r"|Mecanismo equidad intergeneracional):\s*([\d,]+) por ciento",
        text, re.MULTILINE | re.IGNORECASE,
    )
    if len(parts) != 5:  # the page changed: better no total than a wrong one
        return []
    rates = [(name, to_decimal(rate)) for name, rate in parts]
    total = sum(rate for _, rate in rates)
    sum_text = " + ".join(f"{pct(rate)} {named(name)}" for name, rate in rates)
    lines = [f"RETA (self-employed) total contribution rate: {sum_text} = {pct(total)} of the contribution base (base de cotización)."]
    for heading, label in (("Tabla reducida", "reduced table"), ("Tabla general", "general table")):
        band = first_band(text, heading)
        if band:
            income, base = band
            monthly = base * total / 100
            lines.append(
                f"Example, {label}, band 1 (tramo 1, net income {income} euros/month): minimum base "
                f"{euros(base)} x {pct(total)} = {euros(monthly)} a month."
            )
    return lines


def row_numbers(text: str, row_start: str) -> list[Decimal] | None:
    """The numbers in the table row that starts with row_start, e.g. 'Comunes | 23,60 | 4,70 | 28,30'."""
    row = re.search(rf"^{re.escape(row_start)}[^\n]*", text, re.MULTILINE)
    if not row:
        return None
    cells = row.group(0).split("|")[1:]  # skip the row label (it can contain numbers too)
    return [to_decimal(n) for cell in cells for n in re.findall(r"\d+,\d+", cell)]


def general_regime_lines(text: str) -> list[str]:
    """Régimen General (employees): the worker's and the employer's share, by type of contract."""
    common = row_numbers(text, "Comunes |")                         # empresa | trabajador | total
    permanent = row_numbers(text, "Tipo general")                   # desempleo, contrato indefinido
    fixed_term = row_numbers(text, "Contrato duración determinada")  # desempleo, contrato temporal
    training = row_numbers(text, "FORMACIÓN PROFESIONAL")           # empresa | trabajador | total
    fogasa = row_numbers(text, "FOGASA")                            # empresa only
    if not all(row and len(row) >= 2 for row in (common, permanent, fixed_term, training)) or not fogasa:
        return []
    cc, dp, dt, fp = named("contingencias comunes"), named("desempleo"), named("desempleo"), named("formación profesional")
    worker_permanent = common[1] + permanent[1] + training[1]
    worker_fixed = common[1] + fixed_term[1] + training[1]
    employer_permanent = common[0] + permanent[0] + fogasa[0] + training[0]
    lines = [
        f"Régimen General (employees), the worker's share, permanent contract (contrato indefinido): "
        f"{pct(common[1])} {cc} + {pct(permanent[1])} {dp} + {pct(training[1])} {fp} = {pct(worker_permanent)} of the contribution base.",
        f"Régimen General, the worker's share, fixed-term contract (contrato de duración determinada): "
        f"{pct(common[1])} + {pct(fixed_term[1])} {dt} + {pct(training[1])} = {pct(worker_fixed)} of the contribution base.",
        f"Régimen General, the employer's share, permanent contract: {pct(common[0])} + {pct(permanent[0])} + "
        f"{pct(fogasa[0])} {named('fogasa')} + {pct(training[0])} = {pct(employer_permanent)}, plus the work-accident "
        f"premium (tarifa de primas), which the employer alone pays and which depends on the activity.",
    ]
    if re.search(r"equidad intergeneracional", text, re.IGNORECASE):
        lines.append("These totals leave out the intergenerational equity mechanism (MEI): the page names it but gives no rate for it.")
    return lines


CALCULATORS = {RETA_SOURCE: reta_lines, GENERAL_SOURCE: general_regime_lines}


@cache
def lines_for(source_id: str) -> tuple[str, ...]:
    """Read the hand-saved page once and work out its totals (cached, like a memoized selector)."""
    path = MANUAL_DIR / f"{source_id}.txt"
    if source_id not in CALCULATORS or not path.exists():
        return ()
    return tuple(CALCULATORS[source_id](path.read_text(encoding="utf-8")))


def calculated_totals(results) -> list[str]:
    """Totals for the pages among the results, each ending with the source numbers to cite."""
    numbers: dict[str, list[int]] = {}
    for number, (doc, _distance) in enumerate(results, start=1):
        source_id = doc.metadata.get("source_id")
        if source_id in CALCULATORS:
            numbers.setdefault(source_id, []).append(number)
    cited = []
    for source_id, chunk_numbers in numbers.items():
        cite = "".join(f"[{n}]" for n in chunk_numbers)
        cited += [f"{line} {cite}" for line in lines_for(source_id)]
    return cited
