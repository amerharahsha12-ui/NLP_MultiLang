import os

from experiments.data import parse_mlqa_file

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "mlqa_tiny.json")


def test_parse_mlqa_builds_unique_corpus():
    queries, corpus = parse_mlqa_file(FIX)
    assert len(queries) == 3 and len(corpus) == 2
    q1 = queries[0]
    assert q1["question"] == "ما هي عاصمة ألمانيا؟" and q1["answers"] == ["Berlin"]
    assert corpus[q1["context_id"]] == "Berlin ist die Hauptstadt Deutschlands."
    assert queries[0]["context_id"] == queries[1]["context_id"] != queries[2]["context_id"]


def test_parse_mlqa_limit():
    queries, corpus = parse_mlqa_file(FIX, limit=1)
    assert len(queries) == 1 and len(corpus) == 2  # corpus stays complete: it is the search space


def test_strip_markdown_reference():
    from experiments.data import _strip_markdown
    md = "# عنوان\n\nimage here\n\n| a | b |\n|---|---|\n**نص** <br> مهم"
    assert _strip_markdown(md) == "عنوان a b نص مهم"
