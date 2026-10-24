# -*- coding: utf-8 -*-
"""
Spoken-duration estimate, shared by the generator, the QC and the review webapp.

It lives in its own module because three copies of it existed and two were wrong, which
cost a full round of mistaken cap-tightening:

  ko-en  one call measured 147s and was really 81s. The formula charged every character
         the Hangul rate, and that line was 74% Latin - a Latin character takes far less
         time to say than a Hangul syllable.
  vi     measured 143s mean against a true 112s, because the word pattern stopped at
         U+024F while Vietnamese diacritics live in U+1E00-U+1EFF, so "chuyển" counted
         as "chuy" plus "n" and eight words became eleven.

So the rate is chosen per SCRIPT within each line, never per language: a code-switched
line is part dense script and part sparse words, and no single rate covers both.
Calibrated against the v15 measurements.
"""
import re

DENSE = re.compile(r"[가-힯一-鿿぀-ヿ]")   # Hangul, Han, kana
WORDS = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ɏḀ-ỿऀ-ॿ]+")        # incl. Vietnamese, Devanagari
DIGITS = re.compile(r"\d")

DENSE_PER_SEC = 4.5      # syllable-dense scripts: characters per second
WORDS_PER_SEC = 2.5      # alphabetic scripts: words per second
DIGITS_PER_SEC = 3.0     # a digit read aloud on its own


def est_seconds(turns, lang=None):
    """Accepts a record (with a "turns" key) or a list of turns.

    `lang` is accepted and ignored: the rate depends on the script of each line, so the
    language is not needed. The parameter is kept because callers pass it.
    """
    if isinstance(turns, dict) and "turns" in turns:
        turns = turns["turns"]
    total = 0.0
    for x in turns:
        tx = x["text"] if isinstance(x, dict) else str(x)
        total += (len(DENSE.findall(tx)) / DENSE_PER_SEC
                  + len(WORDS.findall(tx)) / WORDS_PER_SEC
                  + len(DIGITS.findall(tx)) / DIGITS_PER_SEC)
    return round(total)
