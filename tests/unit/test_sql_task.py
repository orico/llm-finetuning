from pathlib import Path

import pytest

from ftbench.settings import Settings
from ftbench.tasks import Example, ParsedAnswer, SqlCreateContext, build_task
from ftbench.tasks.splits import make_grouped_splits
from ftbench.tasks.sql_create_context import clean_query, parse_query

REFERENCE = "SELECT name FROM head WHERE born_state <> 'California'"


@pytest.mark.parametrize(
    ("answer", "query", "how"),
    [
        (REFERENCE, REFERENCE, "select"),
        (f"```sql\n{REFERENCE};\n```", REFERENCE, "code block"),
        (f"Here is the query:\n{REFERENCE}\nIt lists the names.", REFERENCE, "select"),
        ("select count(*) from head", "select count(*) from head", "select"),
        (  # found in the data: a ; inside a quoted value is not the end of the query
            'SELECT a FROM t WHERE c = "X-Men ; Magneto"; -- done',
            'SELECT a FROM t WHERE c = "X-Men ; Magneto"',
            "select",
        ),
        ("I do not know.", None, "no query found"),
    ],
)
def test_the_query_is_read_as_written(answer: str, query: str | None, how: str) -> None:
    assert parse_query(answer) == ParsedAnswer(query, how)


@pytest.mark.parametrize(
    "same",
    [
        "select name from head where born_state <> 'California'",
        "SELECT  name\nFROM head WHERE born_state<>'California';",
        'SELECT name FROM head WHERE born_state <> "California"',
    ],
)
def test_format_differences_count_as_the_same_query(same: str) -> None:
    assert clean_query(same) == clean_query(REFERENCE)


@pytest.mark.parametrize(
    "different",
    [
        "SELECT name FROM head WHERE born_state <> 'california'",  # case inside quotes counts
        "SELECT name FROM head WHERE born_state = 'California'",
        "SELECT age FROM head WHERE born_state <> 'California'",
    ],
)
def test_different_queries_do_not_match(different: str) -> None:
    assert clean_query(different) != clean_query(REFERENCE)


def test_is_right_compares_cleaned_queries(tmp_path: Path) -> None:
    task = SqlCreateContext(Settings(home=tmp_path))

    assert task.is_right(parse_query(f"```sql\n{REFERENCE.lower()}\n```"), REFERENCE) is False
    assert task.is_right(parse_query(REFERENCE.replace(" <> ", "<>")), REFERENCE)
    assert not task.is_right(ParsedAnswer(None, "no query found"), REFERENCE)


def test_wrong_answers_are_other_questions_queries(tmp_path: Path) -> None:
    task = build_task("sql", Settings(home=tmp_path))
    examples = [Example(i, f"q{i}", f"SELECT a FROM t{i % 4}") for i in range(20)]

    wrong = task.wrong_answers(examples, seed=0)

    assert all(clean_query(wrong[e.row_id]) != clean_query(e.label) for e in examples)
    assert set(wrong.values()) <= {e.label for e in examples}
    assert wrong == task.wrong_answers(examples, seed=0)


def test_the_prompt_has_the_tables_and_question_and_no_label_list(tmp_path: Path) -> None:
    task = SqlCreateContext(Settings(home=tmp_path))
    shot = Example(1, "Tables: CREATE TABLE t (a INT)\nQuestion: all a?", "SELECT a FROM t")
    asked = Example(2, "Tables: CREATE TABLE u (b INT)\nQuestion: all b?", "SELECT b FROM u")

    chat = task.prompt(asked, [shot], list_labels=True)

    assert [m["role"] for m in chat] == ["user", "assistant", "user"]
    assert (
        "CREATE TABLE t" in chat[0]["content"] and "Reply with the query only" in chat[0]["content"]
    )
    assert chat[1]["content"] == "SELECT a FROM t"
    assert chat[2]["content"] == asked.text


def test_grouped_splits_keep_repeats_together_and_never_overlap() -> None:
    groups = [[i] for i in range(0, 60)] + [[60, 61], [62, 63, 64]]

    splits = make_grouped_splits(groups, train_size=20, check_size=5, test_size=10, seed=0)

    lists = [splits.train, splits.check, splits.spare, splits.test]
    assert (len(splits.train), len(splits.check), len(splits.test)) == (20, 5, 10)
    assert sorted(row for rows in lists for row in rows) == list(range(65))
    for group in ([60, 61], [62, 63, 64]):
        assert sum(1 for rows in lists if set(group) <= set(rows)) == 1, "a group is split"


def test_grouped_splits_refuse_when_rows_run_out() -> None:
    with pytest.raises(ValueError, match="not enough rows"):
        make_grouped_splits([[0], [1]], train_size=2, check_size=1, test_size=1, seed=0)
