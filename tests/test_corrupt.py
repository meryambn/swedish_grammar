"""One example per rule: what the rule does, and that it leaves the text alone when it cannot apply.

    python -m pytest tests
"""

from random import Random

import pytest

from data.corrupt import Corruptor

C = Corruptor(["vi spelade på planen", "fotboll"] * 5)   # tiny vocabulary for the compound rule


@pytest.mark.parametrize("error_type, text, expected", [
    ("verb_form", "Jag kan spela.", "Jag kan spelar."),
    ("verb_form", "Vi har spelat länge.", "Vi har spelade länge."),
    ("agreement", "Det är viktigt.", "Det är viktig."),
    ("agreement", "Vi har ett stort hus.", "Vi har ett stor hus."),
    ("word_order", "Idag går jag hem.", "Idag jag går hem."),
    ("definiteness", "Jag såg det stora huset.", "Jag såg det stora hus."),
    ("pronoun", "Han gav mig boken.", None),          # two options; checked below
    ("gender", "Jag har en bil.", "Jag har ett bil."),
    ("adverb_negation", "Jag går inte hem.", "Jag inte går hem."),
    ("adverb_negation", "Han sa att han inte kommer.", "Han sa att han kommer inte."),
    ("compound", "Vi spelade på fotbollsplanen.", "Vi spelade på fotbolls planen."),
    ("missing_or_extra_word", "Jag vill spela.", "Jag vill att spela."),
])
def test_rule(error_type, text, expected):
    new, description = C.apply(text, error_type, Random(0))
    assert description.startswith(error_type)
    if expected:
        assert new == expected
    assert new != text


def test_pronoun_keeps_capital_letter():
    new, _ = C.apply("Han kom.", "pronoun", Random(0))
    assert new == "Honom kom."


def test_preposition_only_where_required():
    assert C.apply("Vi väntar på bussen.", "preposition", Random(0)) is not None
    assert C.apply("Vi äter efter middagen.", "preposition", Random(0)) is None   # free preposition


@pytest.mark.parametrize("error_type", list(C.rules))
def test_not_applicable_returns_none(error_type):
    assert C.apply("Hej!", error_type, Random(0)) is None
