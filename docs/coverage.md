# Coverage grid

What the assistant must answer for each visa, and which official source answers it.
Each column has matching test questions in `scripts/eval_retrieval.py` (the `REQUIREMENTS`,
`SWITCHING`, `FAMILY`, `TAXES` and `DURATION` groups).

✓ = source in `data/sources.json` · ✗ = gap (no official source yet)

| Visa / permit | Requirements | Switching to or from it | Family | Taxes and Social Security | Duration and renewal |
|---|---|---|---|---|---|
| Digital nomad (teletrabajador internacional) | ✓ UGE teletrabajadores, documentación titular, FAQ | ✓ UGE FAQ (switch at any time if you meet the new permit's rules), Hoja 55 | ✓ UGE documentación familiares | ✓ Beckham (manual + cuadro resumen + 24% / 47% scale), modelo 149, IRPF brackets, Seguridad Social RETA (who must join, 2026 rates), Spain–US Social Security agreement, Spain–US tax treaty (salaries taxed where the work is done), double taxation treaty list and US income guide, deduction for tax paid abroad | ✓ UGE FAQ, Ley 14/2013 (BOE) |
| Employee (cuenta ajena) | ✓ Hoja 12 | ✓ Hoja 55, 55 bis | ✓ Hoja 8 (reagrupación) | ✓ Renta 2025, IRPF brackets (state + every region), Beckham, tax residence, Seguridad Social régimen general (2026 rates), Spain–US Social Security agreement, Spain–US tax treaty, double taxation treaties | ✓ Hoja 12, 13 |
| Self-employed (autónomo, cuenta propia) | ✓ Hoja 14 | ✓ Hoja 55, 55 bis | ✓ Hoja 8 | ✓ AEAT actividades económicas (IRPF, modelo 130, IVA, retenciones), IRPF brackets, Seguridad Social RETA (2026 rates, tarifa plana €80/month for 2023–2025), VAT for clients abroad | ✓ Hoja 14, 15 |
| Highly qualified / EU Blue Card | ✓ Hoja 66, UGE, salary threshold | ✓ Hoja 55 | ~ Hoja 66 (to check), Ley 14/2013 | ✓ Beckham | ✓ Hoja 66, Ley 14/2013 |
| Entrepreneur (innovative business) | ✓ UGE emprendedores, Ley 14/2013 | ✓ UGE FAQ / Ley 14/2013 | ✓ Ley 14/2013 | ✓ Beckham (entrepreneurs since 2023) | ✓ Ley 14/2013 |
| Student stay | ✓ Hoja 1, 4 bis (work up to 30 h) | ✓ Hoja 58 (to employee, autónomo, job search) | ✗ family of students | ✓ tax residence · ✗ treaty exemption for students | ✓ Hoja 1 |
| Job search / start a business after studies | ✓ Hoja 20 | ✓ Hoja 58 | ✗ | ✓ tax residence | ✓ Hoja 20 (up to 24 months) |
| Non-lucrative residence | ✓ Hoja 6 (400% IPREM) | ✓ Hoja 55 bis (to work after 1 year) | ✓ Hoja 6 (+100% IPREM per family member) | ✓ tax residence, non-resident rates (IRNR) | ✓ Hoja 7 (renewal) |
| Family reunification | ✓ Hoja 8 | ✓ Hoja 11 (independent residence) | ✓ Hoja 8 | ✓ tax residence | ✓ Hoja 8 |
| Family of a Spanish / EU citizen | ✓ Hoja 18, 62 | ✓ Hoja 57 (switch from family card) | ✓ Hoja 18, 62 | ✓ tax residence | ✓ Hoja 62 (5-year card) |
| Arraigo sociolaboral | ✓ Hoja 29 | ✓ Hoja 29 (to work permit after 1 year) | ✓ Hoja 31 (arraigo familiar) | ✓ tax residence | ✓ Hoja 29 |
| Long-term residence | ✓ Hoja 49 | ✓ Hoja 49 (5 years from any route) | ✓ Hoja 52 (family of long-term residents) | ✓ tax residence | ✓ Hoja 49 |

## Known gaps

- **Family of students and job seekers:** no dedicated sheet checked yet.
- **Student tax treaty exemption:** only in tax treaties, not on an AEAT summary page.
- **UGE "desempleo" criteria PDF:** the official link points to the investor-visa repeal PDF instead.
- **Social Security agreements with countries other than the US:** only the Spain–US sheet is indexed. The Seguridad Social page that lists every bilateral agreement is on seg-social.es, which blocks scripts, so it would have to be hand-saved in `data/manual/`.
- **Double taxation for countries other than the US:** the treaty list says which countries have a treaty, but only the US has a guide on how its income is taxed and its full treaty text.
- **MEI rate for employees:** the Régimen General page names the intergenerational equity mechanism (MEI) but gives no rate, so the employee totals in `scripts/rate_totals.py` leave it out and say so.
- **Income tax in the País Vasco and Navarra:** they collect their own income tax (régimen foral). The income tax articles of their agreements with the state (Concierto Económico, Ley 12/2002; Convenio Económico, Ley 28/1990) are hand-saved and say so, but their own IRPF rates are not. The app adds a note instead of giving the state scale, which doesn't apply there.
- **Tarifa plana amount for 2026:** the law leaves it to the yearly budget law, and the Seguridad Social page still shows the 2023–2025 figure (€80/month).

## Hand-saved sources

seg-social.es blocks scripts, so its pages were read in a browser and saved in `data/manual/`
(RETA rates, who must join RETA, the reduced RETA fee and tarifa plana, and régimen general rates). Update them by hand
when the rates change. The reduced RETA fee for new autónomos ("tarifa plana") comes from the Seguridad Social page
(€80/month for 2023–2025; no official 2026 figure yet) and article 38 ter of Ley 20/2007, cut out
of the long BOE text.
The income tax articles of the Basque Concierto Económico (Ley 12/2002: arts. 6, 7 and 43.Uno–Tres) and Navarra's Convenio Económico (Ley 28/1990: arts. 1, 8, 9 and 10) are also cut out of the BOE texts, word for word; they are only searched when the user names a place there.

The digital nomad visa is held either as an employee (Régimen General, Beckham via the telework
route) or as a self-employed professional (RETA, modelo 130, at most 20% Spanish clients);
search handles the two separately (`TAX_PROFILES` in `scripts/ask.py`).
