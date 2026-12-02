"""Rule-based Swedish grammatical errors, used to make synthetic training data (E2, E4).

Each rule takes a correct sentence and introduces ONE error of one type from the toy
data's taxonomy (data/error_types.py). Rules are word patterns, not a parser: they are
fast and easy to inspect, at the cost of some noise (a few outputs stay grammatical).

    corruptor = Corruptor(vocabulary)
    corruptor.apply("Det är viktigt.", "agreement", rng)  ->  ("Det är viktig.", "agreement: 'viktigt' -> 'viktig'")

Not covered (need meaning or a lexicon): plural, lexical, garbled. ~7% of toy errors.
"""

import re
from collections import Counter
from random import Random

# --- word lists -------------------------------------------------------------------------
SUBJECT = {"jag", "du", "han", "hon", "vi", "ni", "de", "man"}
PRONOUN_SWAP = {"jag": "mig", "mig": "jag", "du": "dig", "dig": "du", "han": "honom", "honom": "han",
                "hon": "henne", "henne": "hon", "vi": "oss", "oss": "vi", "de": "dem", "dem": "de"}
# Not sin/sitt/sina -> hans/deras: that changes who is meant but often stays grammatical
# ("De satsar på att bredda hans verksamhet").
GENDER_SWAP = {"en": "ett", "ett": "en", "min": "mitt", "mitt": "min", "din": "ditt", "ditt": "din",
               "sin": "sitt", "sitt": "sin", "vår": "vårt", "vårt": "vår"}
PREPOSITIONS = ["i", "på", "till", "med", "av", "från", "vid", "efter", "över", "under", "hos", "mot", "för", "om"]
# words that require one specific preposition (word stem -> preposition): 'vänta på', 'rädd för'.
# Swapping a free preposition ('efter middagen' -> 'till middagen') often stays grammatical; these don't.
GOVERNED = {"vänta": "på", "tänk": "på", "tro": "på", "lyssna": "på", "titta": "på", "satsa": "på",
            "fundera": "på", "bero": "på", "tyck": "om", "handla": "om", "berätta": "om", "dröm": "om",
            "prata": "med", "nöjd": "med", "gift": "med", "jämför": "med", "längta": "efter", "leta": "efter",
            "intresserad": "av", "beroende": "av", "rädd": "för", "ansvar": "för", "tacka": "för",
            "orolig": "för", "känd": "för", "kär": "i", "delta": "i", "stolt": "över", "skratta": "åt"}
MODALS = {"kan", "kunde", "ska", "skall", "skulle", "vill", "ville", "måste", "bör", "borde", "får",
          "brukar", "behöver"}
ADVERBS = {"inte", "aldrig", "alltid", "också", "ofta", "bara", "redan"}
SUBORDINATORS = {"att", "som", "om", "eftersom", "när", "medan", "innan", "tills", "ifall", "fast"}
PLURAL_DETERMINERS = {"de", "dessa", "alla", "många", "flera", "mina", "dina", "sina", "våra", "era"}
DEFINITE_DETERMINERS = {"den", "det", "de"}
FUNCTION_WORDS = (SUBJECT | set(PRONOUN_SWAP) | set(GENDER_SWAP) | set(PREPOSITIONS) | MODALS | ADVERBS
                  | SUBORDINATORS | PLURAL_DETERMINERS | DEFINITE_DETERMINERS
                  | {"och", "men", "eller", "så", "för", "där", "här", "vad", "vem", "hur", "varför",
                     "vilken", "vilket", "vilka", "är", "var", "har", "hade", "det", "den"})

WORD = re.compile(r"([^\W\d_]+)([.,!?;:]*)")  # a word, optionally followed by punctuation


def split_word(token: str) -> tuple[str, str] | None:
    """'huset.' -> ('huset', '.');  None for tokens that are not a plain word (numbers, quotes, ...)."""
    m = WORD.fullmatch(token)
    return (m.group(1), m.group(2)) if m else None


def plain(token: str) -> bool:
    """A word with no punctuation attached: safe to move around."""
    return WORD.fullmatch(token) is not None and token.isalpha()


def low(token: str) -> str:
    return token.lower()


def same_case(old: str, new: str) -> str:
    return new[0].upper() + new[1:] if old[:1].isupper() else new


Edit = tuple[list[str], str]  # new tokens, description of the error


class Corruptor:
    def __init__(self, sentences: list[str]):
        # word frequencies, used to split compounds only into real words
        self.vocab = Counter(w.lower() for s in sentences for w in re.findall(r"[^\W\d_]+", s))
        self.rules = {
            "verb_form": self.verb_form,
            "agreement": self.agreement,
            "word_order": self.word_order,
            "definiteness": self.definiteness,
            "pronoun": self.pronoun,
            "gender": self.gender,
            "adverb_negation": self.adverb_negation,
            "preposition": self.preposition,
            "compound": self.compound,
            "missing_or_extra_word": self.missing_or_extra_word,
        }

    def applicable(self, text: str) -> list[str]:
        """Error types that have at least one place to apply in this text."""
        tokens = text.split()
        return [t for t, rule in self.rules.items() if rule(tokens, Random(0))]

    def apply(self, text: str, error_type: str, rng: Random) -> tuple[str, str] | None:
        """Introduce one error of `error_type`; returns (new text, description) or None if impossible."""
        tokens = text.split()
        edits = self.rules[error_type](tokens, rng)
        if not edits:
            return None
        new_tokens, what = rng.choice(edits)
        new = " ".join(new_tokens)
        return (new, f"{error_type}: {what}") if new != text else None

    # --- helpers ---------------------------------------------------------------------------
    @staticmethod
    def _replace(tokens, i, word) -> Edit:
        """Replace the word at i (keeping its punctuation and capitalisation)."""
        old, tail = split_word(tokens[i])
        out = tokens.copy()
        out[i] = same_case(old, word) + tail
        return out, f"'{old}' -> '{same_case(old, word)}'"

    @staticmethod
    def _swap(tokens, i, j) -> Edit:
        """Swap two neighbouring words, leaving punctuation where it was ('inte kommer.' -> 'kommer inte.').
        Never used on the first word, so capitalisation is unaffected."""
        (wi, ti), (wj, tj) = split_word(tokens[i]), split_word(tokens[j])
        out = tokens.copy()
        out[i], out[j] = wj + ti, wi + tj
        return out, f"'{tokens[i]} {tokens[j]}' -> '{out[i]} {out[j]}'"

    @staticmethod
    def _delete(tokens, i) -> Edit:
        out = tokens[:i] + tokens[i + 1:]
        if i == 0 and out:
            out[0] = same_case(tokens[0], out[0])
        return out, f"'{tokens[i]}' removed"

    def _words(self, tokens):
        """(index, word, lower-case word) for every token that is a word."""
        for i, t in enumerate(tokens):
            parts = split_word(t)
            if parts:
                yield i, parts[0], parts[0].lower()

    # --- rules (each returns every possible edit; the caller picks one at random) ------------
    def verb_form(self, tokens, rng) -> list[Edit]:
        edits = []
        for i, w, lw in self._words(tokens):
            prev = low(tokens[i - 1]) if i else ""
            prev2 = low(tokens[i - 2]) if i > 1 else ""
            after_modal = prev in MODALS | {"att"} or (prev in ADVERBS and prev2 in MODALS)
            if after_modal and lw.endswith("a") and len(lw) >= 3 and lw not in FUNCTION_WORDS:
                edits.append(self._replace(tokens, i, lw + "r"))                 # kan spela -> kan spelar
            if prev in SUBJECT and len(lw) >= 4 and lw[-2:] in ("ar", "er") and lw not in FUNCTION_WORDS:
                edits.append(self._replace(tokens, i, lw[:-2] + "a"))            # jag tycker -> jag tycka
            if prev in {"har", "hade"} and lw.endswith("at") and len(lw) >= 5:
                edits.append(self._replace(tokens, i, lw[:-2] + "ade"))          # har spelat -> har spelade
        return edits

    def agreement(self, tokens, rng) -> list[Edit]:
        edits = []
        for i, w, lw in self._words(tokens):
            prev = low(tokens[i - 1]) if i else ""
            prev2 = low(tokens[i - 2]) if i > 1 else ""
            has_next = i + 1 < len(tokens) and plain(tokens[i])
            if prev == "ett" and has_next and lw.endswith("t") and len(lw) >= 4:
                edits.append(self._replace(tokens, i, lw[:-1]))                  # ett stort hus -> ett stor hus
            if prev in PLURAL_DETERMINERS and has_next and lw.endswith("a") and len(lw) >= 5 \
                    and lw not in FUNCTION_WORDS:
                edits.append(self._replace(tokens, i, lw[:-1]))                  # många stora hus -> många stor hus
            if prev2 == "det" and prev in {"är", "var", "blir", "blev"} and lw.endswith("t") and len(lw) >= 5 \
                    and lw not in FUNCTION_WORDS:
                edits.append(self._replace(tokens, i, lw[:-1]))                  # det är viktigt -> det är viktig
        return edits

    def word_order(self, tokens, rng) -> list[Edit]:
        """Break verb-second order after a fronted phrase: 'Idag går jag' -> 'Idag jag går'."""
        if not tokens or low(tokens[0]) in SUBJECT | SUBORDINATORS | {"det", "den"}:
            return []                          # sentence starts with its subject or a subordinate clause
        for k in range(2, min(6, len(tokens))):
            if not all(plain(t) for t in tokens[:k + 1]):
                break                          # only look before the first punctuation mark
            if low(tokens[k]) in SUBJECT and low(tokens[k - 1]) not in FUNCTION_WORDS:
                return [self._swap(tokens, k - 1, k)]                            # verb + subject -> subject + verb
        return []

    def definiteness(self, tokens, rng) -> list[Edit]:
        edits = []
        for i in range(len(tokens) - 2):
            det, adj, noun = tokens[i], tokens[i + 1], split_word(tokens[i + 2])
            if not (plain(det) and plain(adj) and noun) or low(det) not in DEFINITE_DETERMINERS:
                continue
            ln = noun[0].lower()
            ending = re.search(r"(arna|orna|erna|et|en|an)$", ln)               # definite noun endings
            if not (low(adj).endswith("a") and len(adj) >= 3 and ending):
                continue
            # (dropping 'det' instead often stays grammatical: 'bästa dagen', 'stora torget')
            bare = ln[:-1] if ending.group(1) == "an" else ln[:-2]               # flickan -> flicka, huset -> hus
            if len(bare) >= 2:
                edits.append(self._replace(tokens, i + 2, bare))                 # det stora huset -> det stora hus
        return edits

    def pronoun(self, tokens, rng) -> list[Edit]:
        return [self._replace(tokens, i, PRONOUN_SWAP[lw]) for i, w, lw in self._words(tokens) if lw in PRONOUN_SWAP]

    def gender(self, tokens, rng) -> list[Edit]:
        return [self._replace(tokens, i, GENDER_SWAP[low(t)]) for i, t in enumerate(tokens[:-1])
                if plain(t) and low(t) in GENDER_SWAP and split_word(tokens[i + 1])]

    def adverb_negation(self, tokens, rng) -> list[Edit]:
        edits = []
        for i in range(len(tokens) - 2):
            a, b, c = tokens[i], tokens[i + 1], split_word(tokens[i + 2])      # the last word may end in . , !
            if not (plain(a) and plain(b) and c) or low(a) not in SUBJECT:
                continue
            c = c[0].lower()
            prev = low(tokens[i - 1]) if i else ""
            if (i == 0 or prev in {"och", "men", "så", "eller"}) and low(b) not in FUNCTION_WORDS \
                    and c in ADVERBS:
                edits.append(self._swap(tokens, i + 1, i + 2))                   # jag går inte -> jag inte går
            if prev in SUBORDINATORS and low(b) in ADVERBS and c not in FUNCTION_WORDS:
                edits.append(self._swap(tokens, i + 1, i + 2))                   # att jag inte har -> att jag har inte
        return edits

    def preposition(self, tokens, rng) -> list[Edit]:
        """Swap a preposition that the previous word requires: 'väntar på bussen' -> 'väntar för bussen'."""
        edits = []
        for i in range(1, len(tokens) - 1):
            prep, head = low(tokens[i]), low(tokens[i - 1])
            if not (plain(tokens[i]) and plain(tokens[i - 1])):
                continue
            if any(head.startswith(stem) and len(head) - len(stem) <= 3 and prep == p for stem, p in GOVERNED.items()):
                edits.append(self._replace(tokens, i, rng.choice([q for q in PREPOSITIONS if q != prep])))
        return edits

    def compound(self, tokens, rng) -> list[Edit]:
        """Split a compound into two words (särskrivning): 'fotbollsplan' -> 'fotbolls plan'."""
        edits = []
        for i, w, lw in self._words(tokens):
            if len(lw) < 9:
                continue
            for k in range(3, len(lw) - 3):
                left, right = lw[:k], lw[k:]
                left_ok = self.vocab[left] >= 5 or (left.endswith("s") and self.vocab[left[:-1]] >= 5)
                if left_ok and len(right) >= 4 and self.vocab[right] >= 5:
                    _, tail = split_word(tokens[i])
                    out = tokens.copy()
                    out[i] = f"{w[:k]} {w[k:]}{tail}"
                    edits.append((out, f"'{w}' -> '{w[:k]} {w[k:]}'"))
        return edits

    def missing_or_extra_word(self, tokens, rng) -> list[Edit]:
        edits = []
        for i, t in enumerate(tokens):
            if not plain(t):
                continue
            if i > 0 and low(t) in {"är", "var"}:
                edits.append(self._delete(tokens, i))                            # det är bra -> det bra
            if i == 0 and low(t) == "det" and len(tokens) > 1 and low(tokens[1]) in {"är", "var", "finns", "fanns"}:
                edits.append(self._delete(tokens, 0))                            # Det är kallt -> Är kallt
            nxt = split_word(tokens[i + 1]) if i + 1 < len(tokens) else None
            if low(t) in MODALS and nxt and nxt[0].lower().endswith("a") and nxt[0].lower() not in FUNCTION_WORDS:
                out = tokens[:i + 1] + ["att"] + tokens[i + 1:]
                edits.append((out, f"'att' inserted after '{t}'"))               # kan spela -> kan att spela
        return edits
