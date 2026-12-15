import pytest

from ftbench.tasks.banking77 import normalise, parse_label

LABELS = ("card_arrival", "top_up_failed", "top_up_reverted", "card_payment_not_recognised")


@pytest.mark.parametrize(
    ("answer", "label", "how"),
    [
        ("card_arrival", "card_arrival", "exact"),
        ("  Card Arrival.\n", "card_arrival", "exact"),
        ('"TOP_UP_FAILED"', "top_up_failed", "exact"),
        ("Intent: top_up_reverted (the money came back)", "top_up_reverted", "contains"),
        (
            "\n\nI think it is card_payment_not_recognised",
            "card_payment_not_recognised",
            "contains",
        ),
    ],
)
def test_reads_the_label_despite_spacing_capitals_and_extra_words(
    answer: str, label: str, how: str
) -> None:
    parsed = parse_label(answer, LABELS)

    assert (parsed.label, parsed.reason) == (label, how)


def test_an_answer_with_no_label_is_kept_with_its_reason() -> None:
    parsed = parse_label("I am not sure.", LABELS)

    assert parsed.label is None
    assert parsed.reason == "no intent name found"


def test_normalise_joins_words_with_underscores() -> None:
    assert normalise("  Top-Up  failed! ") == "top_up_failed"
    assert normalise("can't") == "cant"
