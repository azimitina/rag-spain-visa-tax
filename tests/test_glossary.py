from glossary import explain_spanish_terms, explain_terms


def test_adds_english_after_the_first_unexplained_mention():
    text = "Opt in with modelo 149 [3]. Later, modelo 149 is filed again."
    assert explain_terms(text) == (
        "Opt in with modelo 149 (the form to opt into the Beckham regime) [3]. Later, modelo 149 is filed again."
    )


def test_the_three_terms_from_the_retest_get_english():
    english = explain_terms(
        "You pay Impuesto sobre la Renta de no Residentes at 24%. Use modelo 149. "
        "The scale depends on the comunidad autónoma."
    )
    assert "Impuesto sobre la Renta de no Residentes (non-resident income tax)" in english
    assert "modelo 149 (the form to opt into the Beckham regime)" in english
    assert "comunidad autónoma (autonomous region" in english


def test_leaves_terms_the_model_already_explained():
    text = "Régimen General (the general Social Security scheme for employees) applies. Later, Régimen General again."
    assert explain_terms(text) == text


def test_a_term_inside_parentheses_is_already_the_explanation():
    text = "Non-resident income tax (IRNR) is 24%."
    assert explain_terms(text) == text


def test_an_acronym_in_parentheses_is_not_an_explanation():
    english = explain_terms("**Impuesto sobre la Renta de no Residentes** (IRNR) is 24% [2].")
    assert english == "**Impuesto sobre la Renta de no Residentes** (IRNR, non-resident income tax) is 24% [2]."


def test_markdown_bold_stays_around_the_term():
    assert explain_terms("Use **modelo 149**.") == "Use **modelo 149** (the form to opt into the Beckham regime)."


def test_acronyms_match_whole_words_in_capitals_only():
    text = "The smi of reta and SMIs."
    assert explain_terms(text) == text


def test_only_the_english_part_changes():
    answer = "## English\nUse modelo 149 [1].\n\n## Español\nUsa el modelo 149 [1]."
    english, spanish = explain_spanish_terms(answer).split("## Español")
    assert "modelo 149 (the form" in english
    assert spanish == "\nUsa el modelo 149 [1]."


def test_reta_terms_get_english():
    english = explain_terms("Your base de cotización in tramo 1 of the tabla reducida.")
    assert "base de cotización (the amount" in english
    assert "tramo 1 (income band)" in english
    assert "tabla reducida (the reduced table" in english


def test_terms_inside_a_url_are_left_alone():
    from glossary import explain_terms
    text = "See https://sede.agenciatributaria.gob.es/IRPF.html for details."
    assert explain_terms(text) == text


def test_a_term_after_a_url_is_still_explained():
    from glossary import explain_terms
    text = "See https://sede.agenciatributaria.gob.es/IRPF.html. IRPF is due in June."
    assert explain_terms(text) == "See https://sede.agenciatributaria.gob.es/IRPF.html. IRPF (personal income tax) is due in June."


def test_a_possessive_keeps_its_s_before_the_explanation():
    assert explain_terms("RETA's contribution base is 950 euros.") == (
        "RETA's (the Social Security scheme for the self-employed) contribution base is 950 euros.")


def test_a_rate_in_parentheses_is_not_an_explanation():
    assert "the Social Security scheme for the self-employed" in explain_terms("Your total RETA (31.50%) applies.")


def test_regimen_general_of_immigration_is_not_called_social_security():
    assert explain_terms("You can switch under the régimen general de extranjería.") == (
        "You can switch under the régimen general de extranjería.")
    assert explain_terms("You move to the régimen general once you have a contract.") == (
        "You move to the régimen general once you have a contract.")
    assert "(the general Social Security scheme for employees)" in explain_terms(
        "Under the Régimen General you pay Social Security at 4.70%.")
