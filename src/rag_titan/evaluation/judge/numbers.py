"""
Numbers with their units, found by code, so a wrong number never needs a model to be caught.

    numbers_of("Return it within 14 working days or pay 150 €.")
    # [{"value": 14.0, "unit": "day", "text": "14 working days"},
    #  {"value": 150.0, "unit": "euro", "text": "150 €"}]
    compare_numbers("within 15 days", "within 14 days")
    # {"wrong": ["15 days (the evidence says 14 days)"], "derived": [], "elsewhere": []}

Words count too ("six hours" is 6 hours), but not "one" (a pronoun as often as a number) and
not the digits of a code ("Fennick M3"). A number of the answer the evidence does not have is
"wrong", unless simple arithmetic on two evidence numbers of the same unit gives it ("derived",
left to the judges: the difference of 150 and 40 euros is 110 euros) or it stands next to the
quote in the document ("elsewhere": the quote is too short to prove it).
"""

import re

from rag_titan.evaluation.golden_template import STOP_WORDS

WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
         "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
         "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000}
SYMBOLS = {"€": "euro", "$": "dollar", "£": "pound", "%": "percent", "eur": "euro",
           "usd": "dollar", "gbp": "pound", "per cent": "percent"}
# words between a number and its unit: "14 working days" is 14 days
FILLERS = {"working", "business", "calendar", "consecutive", "full", "more", "extra", "whole"}
WORD_NUMBER = "|".join(sorted(WORDS, key=len, reverse=True))
NUMBER = re.compile(
    r"(?P<before>[€$£])?\s?"
    r"(?:(?<![A-Za-z0-9.,])(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:st|nd|rd|th)?(?![A-Za-z0-9])"
    rf"|\b(?P<word>(?:{WORD_NUMBER})(?:-(?:{WORD_NUMBER}))?)\b)"
    r"(?:\s?(?P<after>%|€|per cent)|-(?P<joined>[a-z]+))?", re.I)
NEXT_WORD = re.compile(r"\s+([A-Za-z]+)")


def numbers_of(text):
    """
    Return the numbers of a text: [{"value", "unit" (or None), "text"}], in order.

    Args:
        text: any text.
    """
    found = []
    for match in NUMBER.finditer(text or ""):
        value = _value(match)
        if value is None:
            continue
        unit, end = _unit(match, text)
        found.append({"value": value, "unit": unit, "text": text[match.start():end].strip()})
    return found


def compare_numbers(answer, evidence, nearby=""):
    """
    Return {"wrong", "derived", "elsewhere"}: the answer's numbers the evidence does not have.

    Args:
        answer: the expected answer (or one claim of it).
        evidence: the text of the evidence quotes.
        nearby: the document text around the quotes.
    """
    have = numbers_of(evidence)
    result = {"wrong": [], "derived": [], "elsewhere": []}
    for number in numbers_of(answer):
        if any(_same(number, other) for other in have):
            continue
        if any(_same(number, other) for other in numbers_of(nearby)):
            result["elsewhere"].append(number["text"])
        elif _derived(number, have):
            result["derived"].append(number["text"])
        else:
            said = [other["text"] for other in have if other["unit"] == number["unit"]
                    and number["unit"]] or [other["text"] for other in have]
            hint = f" (the evidence says {', '.join(said)})" if said else ""
            result["wrong"].append(number["text"] + hint)
    return result


def _value(match):
    """The number of a match as a float; None for the word "one" ("one must", "one of")."""
    if match.group("digits"):
        return float(match.group("digits").replace(",", ""))
    word = match.group("word").lower()
    if word == "one":                 # too often a pronoun; the digit 1 still counts
        return None
    return float(sum(WORDS[part] for part in word.split("-")))


def _unit(match, text):
    """(The unit of a number, or None; where the number's text ends)."""
    symbol = match.group("before") or match.group("after")
    if symbol:
        return SYMBOLS.get(symbol.lower(), symbol.lower()), match.end()
    if match.group("joined"):                       # "14-day notice"
        return _singular(match.group("joined")), match.end()
    end, words = match.end(), 0
    while words < 3:
        following = NEXT_WORD.match(text, end)
        if not following:
            return None, match.end()
        word = following.group(1).lower()
        if word in FILLERS:
            end, words = following.end(), words + 1
            continue
        if word in STOP_WORDS or word in WORDS:
            return None, match.end()
        return SYMBOLS.get(word, _singular(word)), following.end()
    return None, match.end()


def _singular(word):
    """days -> day, policies -> policy (enough to compare units)."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def _same(number, other):
    """True for the same value, with the same unit or a unit only one of them says."""
    if abs(number["value"] - other["value"]) > 1e-9:
        return False
    return number["unit"] is None or other["unit"] is None or number["unit"] == other["unit"]


def _derived(number, have):
    """True when a sum, difference, product or ratio of two evidence numbers gives it."""
    values = [other["value"] for other in have
              if number["unit"] is None or other["unit"] in (None, number["unit"])]
    for first in range(len(values)):
        for second in range(first + 1, len(values)):
            a, b = values[first], values[second]
            options = [a + b, abs(a - b), a * b] + [x / y for x, y in ((a, b), (b, a)) if y]
            if any(abs(option - number["value"]) < 1e-6 for option in options):
                return True
    return False
