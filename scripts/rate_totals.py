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

# --- Income requirements in euros ----------------------------------------------------------
# Visa pages set income as a percentage of the minimum wage (SMI) or of the IPREM ("200% del
# SMI", "400% del IPREM") and never give the euro amount. A tester asked "how many euros a
# month?" and got "the sources don't give the euro amount", although the 2026 values are on
# the hand-saved Régimen General page. So, like the RETA total, the euros are worked out here.
#
# The SMI is paid in 14 payments a year (€1,221 x 14 = €17,094). Monthly income requirements
# use the yearly amount spread over 12 months (€1,424.50), as the immigration office does for
# the digital nomad visa: 200% = €2,849 a month in 2026, not 2 x €1,221.

INCOME_ADDED_FOR = "income"  # metadata["added_for"] on a chunk added only for these euro amounts
SMI_LINE = re.compile(r"\(SMI\) (\d{4}):[^\n]*?mensual ([\d.,]+) euros; anual ([\d.,]+) euros")
IPREM_LINE = re.compile(r"\(IPREM\) (\d{4}):[^\n]*?mensual ([\d.,]+) euros")
# "200% del SMI", "el 75 % del salario mínimo interprofesional", "400 por ciento del IPREM"
PERCENT_OF = re.compile(
    r"(\d{1,3})\s*(?:%|por ciento)\s*(?:del?\s+)?(?:(?:el|la)\s+)?(?:indicador público de renta de efectos múltiples\s*)?"
    r"(SMI|salario m[ií]nimo interprofesional|IPREM)",
    re.IGNORECASE,
)


# The rules the visa pages use, so the totals are there even when the chunk that states a
# percentage wasn't retrieved (a run that only found "75%" and "25%" told a couple that €1,068
# was enough). Digital nomad visa: 200% of the SMI for the holder, 75% for the first family
# member, 25% for each further one. Non-lucrative: 400% of the IPREM, 100% per family member.
SMI_RULE = (200, 75, 25)
IPREM_RULE = (400, 100)


SMI_MENTION = re.compile(r"\bSMI\b|salario m[ií]nimo|minimum wage", re.IGNORECASE)
IPREM_MENTION = re.compile(r"\bIPREM\b|indicador público de renta", re.IGNORECASE)


def benchmark_percentages(texts: list[str]) -> dict[str, list[int]] | None:
    """Which benchmarks the retrieved visa pages use, with any other percentage they ask for ("150% del IPREM").

    A key is missing when no page mentions that benchmark, so a digital nomad question
    doesn't get the IPREM lines.
    """
    found: dict[str, list[int]] = {}
    if any(SMI_MENTION.search(t) for t in texts):
        found["SMI"] = []
    if any(IPREM_MENTION.search(t) for t in texts):
        found["IPREM"] = []
    for text in texts:
        for number, name in PERCENT_OF.findall(text):
            key = "IPREM" if name.upper() == "IPREM" else "SMI"
            if int(number) not in found.setdefault(key, []):
                found[key].append(int(number))
    return found


def income_lines(text: str, percentages: dict[str, list[int]]) -> list[str]:
    """The SMI and IPREM in euros, the two visa rules worked out for families, and any other percentage found."""
    lines = []
    smi, iprem = SMI_LINE.search(text), IPREM_LINE.search(text)
    if smi and "SMI" in percentages:
        year, monthly14, yearly = smi.group(1), to_decimal(smi.group(2)), to_decimal(smi.group(3))
        per_month = yearly / 12
        lines.append(
            f"Minimum wage (SMI, salario mínimo interprofesional) {year}: {euros(yearly)} a year, paid in 14 payments of "
            f"{euros(monthly14)}; spread over 12 months that is {euros(per_month)} a month, the amount monthly income "
            f"requirements are worked out on."
        )
        holder, first, further = SMI_RULE
        lines.append(
            f"Income rule of {holder}% of the SMI for the holder, {first}% for the first family member and {further}% for each "
            f"further one, each added on top of the holder's (the digital nomad visa's rule): holder alone = {holder}% = {euros(per_month * holder / 100)} a month; "
            + "; ".join(f"holder + {n} family member{'s' if n > 1 else ''} = {holder + first + further * (n - 1)}% = "
                        f"{euros(per_month * (holder + first + further * (n - 1)) / 100)} a month" for n in (1, 2, 3))
            + "."
        )
        for percent in percentages["SMI"]:
            if percent not in SMI_RULE:
                lines.append(f"{percent}% of the SMI = {euros(per_month * percent / 100)} a month.")
    if iprem and "IPREM" in percentages:
        year, monthly = iprem.group(1), to_decimal(iprem.group(2))
        lines.append(f"IPREM {year}: {euros(monthly)} a month ({euros(monthly * 12)} a year).")
        holder, each = IPREM_RULE
        lines.append(
            f"Income rule of {holder}% of the IPREM for the holder and {each}% for each family member (the non-lucrative "
            f"permit's rule): holder alone = {holder}% = {euros(monthly * holder / 100)} a month; "
            + "; ".join(f"holder + {n} family member{'s' if n > 1 else ''} = {holder + each * n}% = "
                        f"{euros(monthly * (holder + each * n) / 100)} a month" for n in (1, 2, 3))
            + "."
        )
        for percent in percentages["IPREM"]:
            if percent not in IPREM_RULE:
                lines.append(f"{percent}% of the IPREM = {euros(monthly * percent / 100)} a month.")
    return lines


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
    income_numbers: list[int] = []
    for number, (doc, _distance) in enumerate(results, start=1):
        source_id = doc.metadata.get("source_id")
        if source_id == GENERAL_SOURCE and ("(SMI)" in doc.page_content or "(IPREM)" in doc.page_content):
            income_numbers.append(number)
        if source_id in CALCULATORS and doc.metadata.get("added_for") != INCOME_ADDED_FOR:
            numbers.setdefault(source_id, []).append(number)
    cited = []
    for source_id, chunk_numbers in numbers.items():
        cite = "".join(f"[{n}]" for n in chunk_numbers)
        cited += [f"{line} {cite}" for line in lines_for(source_id)]
    if income_numbers:
        path = MANUAL_DIR / f"{GENERAL_SOURCE}.txt"
        visa = [(n, doc.page_content) for n, (doc, _d) in enumerate(results, start=1)
                if doc.metadata.get("area") == "visa" and (SMI_MENTION.search(doc.page_content) or IPREM_MENTION.search(doc.page_content))]
        visa_texts = [text for _n, text in visa]
        # The euro values come from the Régimen General page, the percentages from the visa pages.
        cite = "".join(f"[{n}]" for n in sorted({*income_numbers, *(n for n, _t in visa)}))
        if path.exists():
            cited += [f"{line} {cite}" for line in income_lines(path.read_text(encoding="utf-8"), benchmark_percentages(visa_texts))]
    return cited
