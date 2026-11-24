# Coverage grid

What the assistant must answer for each visa, and which official source answers it.
Each column has matching test questions in `scripts/eval_retrieval.py` (the `REQUIREMENTS`,
`SWITCHING`, `FAMILY`, `TAXES` and `DURATION` groups).

✓ = source in `data/sources.json` · ✗ = gap (no official source yet)

| Visa / permit | Requirements | Switching to or from it | Family | Taxes and Social Security | Duration and renewal |
|---|---|---|---|---|---|
| Digital nomad (teletrabajador internacional) | ✓ UGE teletrabajadores, documentación titular, FAQ | ✓ UGE FAQ (switch at any time if you meet the new permit's rules), Hoja 55 | ✓ UGE documentación familiares | ✓ Beckham (manual + cuadro resumen), modelo 149, Seguridad Social RETA (who must join, 2026 rates) | ✓ UGE FAQ, Ley 14/2013 (BOE) |
| Employee (cuenta ajena) | ✓ Hoja 12 | ✓ Hoja 55, 55 bis | ✓ Hoja 8 (reagrupación) | ✓ Renta 2025, Beckham, tax residence, Seguridad Social régimen general (2026 rates) | ✓ Hoja 12, 13 |
| Self-employed (autónomo, cuenta propia) | ✓ Hoja 14 | ✓ Hoja 55, 55 bis | ✓ Hoja 8 | ✓ AEAT actividades económicas (IRPF, modelo 130, IVA, retenciones), Seguridad Social RETA (2026 rates) | ✓ Hoja 14, 15 |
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

## Hand-saved sources

seg-social.es blocks scripts, so its pages were read in a browser and saved in `data/manual/`
(RETA rates and who must join, régimen general rates, SMI and IPREM 2026). Update them by hand
when the rates change.
