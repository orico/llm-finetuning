import pytest

from ftbench.models import MODELS, UnknownModelError, get_model


def test_every_model_is_pinned_to_a_full_commit() -> None:
    for model in MODELS.values():
        assert len(model.revision) == 40


def test_unknown_model_names_the_known_ones() -> None:
    assert get_model("gemma270m").hf_id == "google/gemma-3-270m-it"
    with pytest.raises(UnknownModelError, match="gemma270m"):
        get_model("nope")
