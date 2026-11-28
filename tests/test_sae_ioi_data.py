"""Check the split and matching rules without model or tokenizer downloads."""

import re
import unittest
import zlib
from collections import Counter
from itertools import combinations

from sae_ioi_data import SPLIT_NAMES, SPLIT_TEMPLATES, build_split


class TokenizerFixture:
    bos_token_id = 0

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        pieces = re.findall(r" ?[A-Za-z]+| ?[^\w\s]", text)
        return [zlib.crc32(piece.encode()) for piece in pieces]


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TokenizerFixture()
        self.development = build_split(self.tokenizer, "development", 42)
        self.test = build_split(self.tokenizer, "test", 42)

    def test_split_is_deterministic_and_held_out(self):
        again = build_split(self.tokenizer, "test", 42)
        self.assertEqual(again, self.test)
        self.assertEqual(again.metadata(), self.test.metadata())
        self.assertNotEqual(build_split(self.tokenizer, "test", 43).metadata(), self.test.metadata())
        development, test = self.development.metadata(), self.test.metadata()
        self.assertTrue(set(development["names"]).isdisjoint(test["names"]))
        self.assertTrue(set(development["template_families"]).isdisjoint(test["template_families"]))
        self.assertTrue(set(development["template_families"].values()).isdisjoint(
            test["template_families"].values()
        ))
        self.assertTrue({pair.pair_id for pair in self.development.pairs}.isdisjoint(
            pair.pair_id for pair in self.test.pairs
        ))

    def test_matched_pairs_are_complete_and_balanced(self):
        for split in (self.development, self.test):
            with self.subTest(split=split.name):
                self.assertEqual(split.metadata()["matched_pairs"], 156)
                self.assertEqual(split.metadata()["oriented_examples"], 312)
                self.assertEqual(len({pair.pair_id for pair in split.pairs}), len(split.pairs))
                expected_pairs = Counter(frozenset(p) for p in combinations(SPLIT_NAMES[split.name], 2))
                for family in SPLIT_TEMPLATES[split.name]:
                    pairs = [pair for pair in split.pairs if pair.family == family]
                    self.assertEqual(Counter(frozenset((p.first, p.second)) for p in pairs), expected_pairs)
                    self.assertEqual(Counter(p.first for p in pairs), Counter(p.second for p in pairs))

    def test_roles_swap_at_one_token_with_fixed_first_mentions(self):
        for split in (self.development, self.test):
            with self.subTest(split=split.name):
                self.assertGreater(len({pair.views[0].end for pair in split.pairs}), 1)
                for pair in split.pairs:
                    self.check_pair_views(pair)

    def check_pair_views(self, pair):
        first_id = self.tokenizer.encode(f" {pair.first}", add_special_tokens=False)[0]
        second_id = self.tokenizer.encode(f" {pair.second}", add_special_tokens=False)[0]
        a, b = pair.views
        self.assertEqual(a.clean_tokens, b.corrupted_tokens)
        self.assertEqual(a.corrupted_tokens, b.clean_tokens)
        self.assertEqual(a.answer_tokens, (second_id, first_id))
        self.assertEqual(b.answer_tokens, (first_id, second_id))
        self.assertEqual(a.name_positions, b.name_positions[::-1])
        self.assertLess(a.name_positions[1], a.name_positions[0])

        for view in pair.views:
            for tokens in (view.clean_tokens, view.corrupted_tokens):
                self.assertEqual(view.end, len(tokens) - 1)
                self.assertEqual(tokens[0], self.tokenizer.bos_token_id)
                self.assertEqual(tuple(tokens.index(t) for t in view.answer_tokens), view.name_positions)
            changed = [
                i for i, (clean, corrupted) in enumerate(zip(view.clean_tokens, view.corrupted_tokens))
                if clean != corrupted
            ]
            self.assertEqual(len(changed), 1)
            repeat_position = changed[0]
            self.assertLess(max(view.name_positions), repeat_position)
            self.assertLess(repeat_position, view.end)
            self.assertEqual(view.clean_tokens[repeat_position], view.answer_tokens[1])
            self.assertEqual(view.corrupted_tokens[repeat_position], view.answer_tokens[0])

    def test_split_rejects_non_single_token_names(self):
        class SplitNameTokenizer(TokenizerFixture):
            def encode(self, text, *, add_special_tokens):
                if text == " Alice":
                    return [1, 2]
                return super().encode(text, add_special_tokens=add_special_tokens)

        with self.assertRaisesRegex(ValueError, "one GPT-2 token.*'Alice'"):
            build_split(SplitNameTokenizer(), "development", 42)
