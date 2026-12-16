from __future__ import annotations

import itertools
import random
import unicodedata

import pytest

from ruleforge.core import string_normalizer as sn

FLAGS = [dict(zip(("casefold", "collapse_inline_whitespace", "preserve_newlines"), values))
         for values in itertools.product((True, False), repeat=3)]

PIECES = ["a", "B", "\r", "\r\n", "\n", "\n\n\n", "  ", "\t", " ,", ";  x", "​", "­", "ﬁ", "é",
          "—", "’", " ", "٣", "ß", "  \n", "\u0007", "!", "%"]


def mixtures(seed: int, count: int = 200) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(PIECES) for _ in range(rng.randint(1, 12))) for _ in range(count)]


@pytest.mark.parametrize("flags", FLAGS, ids=lambda flags: "-".join(k for k, v in flags.items() if v) or "none")
def test_the_offset_mapped_string_is_the_plain_normalization(flags):
    for text in mixtures(sum(flags.values())):
        normalized, offsets = sn.normalize_with_offset_map(text, **flags)
        assert normalized == sn.normalize_for_match(text, **flags), repr(text)
        assert len(offsets) == len(normalized) and all(0 <= index < len(text) for index in offsets), repr(text)


def test_an_offset_points_at_the_character_it_came_from():
    text = "Ab\r\ncd  ,e"
    normalized, offsets = sn.normalize_with_offset_map(text)
    assert normalized == "ab\ncd, e"
    assert [text[index] for index in offsets] == ["A", "b", "\n", "c", "d", ",", ",", "e"]
    assert sn.normalize_with_offset_map("") == ("", []) and sn.normalize_with_offset_map(None) == ("", [])


class _Database:
    """The Unicode database, but for the lookups a test takes away."""

    def __init__(self, *missing: str):
        self.missing = missing

    def __getattr__(self, name):
        if name in self.missing:
            def lookup(ch, *default):
                raise ValueError(f"no {name} for {ch!r}")
            return lookup
        return getattr(unicodedata, name)


@pytest.mark.parametrize(("missing", "expected"), [(("digit",), "3"), (("digit", "numeric"), "٣")])
def test_a_digit_the_database_cannot_value_falls_back_to_its_numeric_value_then_to_itself(monkeypatch, missing,
                                                                                          expected):
    monkeypatch.setattr(sn, "unicodedata", _Database(*missing))
    assert sn._ascii_digit("٣") == expected  # ARABIC-INDIC DIGIT THREE
    assert sn._ascii_digit("7") == "7"
    assert sn.normalize_with_offset_map("x٣", casefold=False) == (f"x{expected}", [0, 1])
