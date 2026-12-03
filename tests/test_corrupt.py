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


def test_possessive_is_not_swapped():
    # sin -> hans changes who is meant but often stays grammatical, so the pronoun rule leaves it alone
    assert C.apply("De sålde sitt hus.", "pronoun", Random(0))[0] == "Dem sålde sitt hus."


def test_two_errors_never_edit_the_same_word():
    from data.build_synthetic import track_edit
    after_first = track_edit("Han tog sin bil".split(), "Han tog sitt bil".split(), [True] * 4)
    assert track_edit("Han tog sitt bil".split(), "Han tog hans bil".split(), after_first) is None
    assert track_edit("Han tog sitt bil".split(), "Honom tog sitt bil".split(), after_first) == [False, True, False, True]


N = Corruptor(["a"], new_rules=True)   # with the 6 new rules (E11)


@pytest.mark.parametrize("error_type, text, expected", [
    ("tense", "I går åt vi pizza.", "I går äter vi pizza."),
    ("tense", "Vi spelade fotboll i går.", "Vi spelar fotboll i går."),
    ("comparative", "Hon är yngre än sin bror.", "Hon är mer ung än sin bror."),
    ("plural", "Han har två söner.", "Han har två sonar."),
    ("plural", "Jag har många bilar.", "Jag har många biler."),
    ("reflexive", "Jag känner mig trött.", "Jag känner sig trött."),
    ("predicative_agreement", "Vi var tvungna att stanna.", "Vi var tvungen att stanna."),
    ("preposition_more", "Vi sover på kvällen.", "Vi sover i kvällen."),
])
def test_new_rule(error_type, text, expected):
    new, description = N.apply(text, error_type, Random(0))
    assert description.startswith(error_type)
    assert new == expected


@pytest.mark.parametrize("error_type, text", [
    ("tense", "Jag åt pizza."),                       # no time phrase: past tense is fine
    ("tense", "Hon sov i går, och han verkade pigg."),   # only the clause with the time phrase may change
    ("reflexive", "De sålde sitt hus."),              # 'deras' can be grammatical
    ("reflexive", "Hon ångrade sig."),                # 'ångrade dem' is grammatical
    ("reflexive", "Hon lärde sig simma."),            # 'lärde henne' is grammatical
    ("predicative_agreement", "Vi var hemma."),       # not an adjective
    ("plural", "Han har två bröder."),                # a word from the toy train errors
])
def test_new_rule_avoids_doubtful_swaps(error_type, text):
    results = [" ".join(edit[0]) for edit in N.rules[error_type](text.split(), Random(0))]
    assert not any("verkar" in r for r in results) if "verkade" in text else results == []


def test_new_rules_are_off_by_default():
    assert len(C.rules) == 10 and not C.new_rules and len(N.rules) == 16
