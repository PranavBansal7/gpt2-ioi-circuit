"""The original four matched prompt pairs for the residual-patching sanity check."""

TEMPLATES = [
    "When John and Mary went to the shops,{} gave the bag to",
    "When Tom and James went to the park,{} gave the ball to",
    "When Dan and Sid went to the shops,{} gave an apple to",
    "After Martin and Amy went to the park,{} gave a drink to",
]

NAME_PAIRS = [
    (" Mary", " John"),
    (" Tom", " James"),
    (" Dan", " Sid"),
    (" Martin", " Amy"),
]

PROMPTS = [
    template.format(subject)
    for template, (io_name, subject_name) in zip(TEMPLATES, NAME_PAIRS)
    for subject in (subject_name, io_name)
]
ANSWER_NAME_PAIRS = [
    names[::direction]
    for names in NAME_PAIRS
    for direction in (1, -1)
]
