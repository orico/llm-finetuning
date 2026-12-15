from ftbench.settings import Settings
from ftbench.tasks.banking77 import Banking77
from ftbench.tasks.base import Example


class FixedLabels(Banking77):
    labels = ("card_arrival", "top_up_failed")  # type: ignore[assignment]


TASK = FixedLabels(Settings())
SHOT = Example(1, "Where is my card?", "card_arrival")
QUESTION = Example(2, "My top-up failed", "top_up_failed")


def test_listed_prompt_names_the_labels_once_and_shots_are_earlier_turns() -> None:
    chat = TASK.prompt(QUESTION, [SHOT], list_labels=True)

    assert [m["role"] for m in chat] == ["user", "assistant", "user"]
    assert "card_arrival, top_up_failed" in chat[0]["content"]
    assert chat[0]["content"].endswith("Message: Where is my card?")
    assert chat[1]["content"] == "card_arrival"
    assert chat[2]["content"] == "Message: My top-up failed"


def test_short_prompt_has_no_label_list() -> None:
    (only,) = TASK.prompt(QUESTION, [], list_labels=False)

    assert "card_arrival" not in only["content"]
    assert only["content"].endswith("Message: My top-up failed")
