"""Frozen name and template splits for the layer-9 SAE IOI experiment."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass


SPLIT_NAMES = {
    "development": (
        "Alice", "Bob", "Claire", "Daniel", "Emma", "Frank", "Grace",
        "Henry", "Jack", "Linda", "Mark", "Nina", "Peter",
    ),
    "test": (
        "Aaron", "Ben", "Carol", "David", "Emily", "George", "Helen",
        "Jamie", "Laura", "Michael", "Rachel", "Sarah", "William",
    ),
}

SPLIT_TEMPLATES = {
    "development": {
        "arrival": "When {first} and {second} arrived at the station, {subject} gave a ticket to",
        "joint_activity": (
            "While {first} and {second} were preparing dinner, {subject} passed a plate to"
        ),
    },
    "test": {
        "two_sentences": (
            "Yesterday, {first} and {second} went to the market. Then {subject} handed a basket to"
        ),
        "coordinated_clauses": (
            "At the office, {first} and {second} sorted the mail, and {subject} delivered a letter to"
        ),
    },
}


@dataclass(frozen=True)
class IOIView:
    clean_tokens: tuple[int, ...]
    corrupted_tokens: tuple[int, ...]
    answer_tokens: tuple[int, int]  # clean IO, clean subject
    name_positions: tuple[int, int]  # first mention of clean IO, clean subject
    end: int


@dataclass(frozen=True)
class IOIPair:
    pair_id: str
    family: str
    first: str
    second: str
    views: tuple[IOIView, IOIView]


@dataclass(frozen=True)
class IOISplit:
    name: str
    seed: int
    pairs: tuple[IOIPair, ...]

    def metadata(self) -> dict:
        manifest = json.dumps([asdict(pair) for pair in self.pairs], separators=(",", ":"))
        return {
            "name": self.name,
            "seed": self.seed,
            "matched_pairs": len(self.pairs),
            "oriented_examples": 2 * len(self.pairs),
            "names": list(SPLIT_NAMES[self.name]),
            "template_families": dict(SPLIT_TEMPLATES[self.name]),
            "pair_manifest_sha256": hashlib.sha256(manifest.encode("utf-8")).hexdigest(),
        }


def _pair_views(tokenizer, template, first, second, name_tokens) -> tuple[IOIView, IOIView]:
    prompts = tuple(
        template.format(first=first, second=second, subject=subject)
        for subject in (first, second)
    )
    tokens = tuple(
        (tokenizer.bos_token_id, *tokenizer.encode(prompt, add_special_tokens=False))
        for prompt in prompts
    )
    first_id, second_id = name_tokens[first], name_tokens[second]
    first_in_a = [i for i, token in enumerate(tokens[0]) if token == first_id]
    second_in_a = [i for i, token in enumerate(tokens[0]) if token == second_id]
    first_in_b = [i for i, token in enumerate(tokens[1]) if token == first_id]
    second_in_b = [i for i, token in enumerate(tokens[1]) if token == second_id]
    changed = [i for i, (a, b) in enumerate(zip(*tokens)) if a != b]
    if (
        len(tokens[0]) != len(tokens[1])
        or len(first_in_a) != 2
        or len(second_in_a) != 1
        or first_in_b != first_in_a[:1]
        or second_in_b != second_in_a + first_in_a[1:]
        or changed != first_in_a[1:]
        or not first_in_a[0] < second_in_a[0] < first_in_a[1] < len(tokens[0]) - 1
    ):
        raise ValueError(f"Expected one token change at the repeated subject: {prompts!r}")

    end = len(tokens[0]) - 1
    first_pos, second_pos = first_in_b[0], second_in_a[0]
    return (
        IOIView(tokens[0], tokens[1], (second_id, first_id), (second_pos, first_pos), end),
        IOIView(tokens[1], tokens[0], (first_id, second_id), (first_pos, second_pos), end),
    )


def build_split(tokenizer, split: str, seed: int) -> IOISplit:
    """Use every unordered name pair once per family with balanced mention order."""
    names = SPLIT_NAMES[split]
    if tokenizer.bos_token_id is None:
        raise ValueError("The tokenizer must have a BOS token.")
    name_tokens = {}
    for name in names:
        tokens = tokenizer.encode(f" {name}", add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"Expected one GPT-2 token for leading-space name {name!r}.")
        name_tokens[name] = tokens[0]
    if len(set(name_tokens.values())) != len(names):
        raise ValueError("Each name must have a distinct token ID.")

    rng = random.Random(f"{split}:{seed}")
    pairs = []
    for family, template in SPLIT_TEMPLATES[split].items():
        order = rng.sample(names, len(names))
        # Half the cyclic offsets cover each unordered pair once and give each
        # name the same number of first and second mentions in this family.
        for index, first in enumerate(order):
            for offset in range(1, (len(order) + 1) // 2):
                second = order[(index + offset) % len(order)]
                pairs.append(IOIPair(
                    f"{split}/{family}/{first}-{second}", family, first, second,
                    _pair_views(tokenizer, template, first, second, name_tokens),
                ))
    rng.shuffle(pairs)
    return IOISplit(split, seed, tuple(pairs))
