from idp_core.generation import build_messages


def test_messages_contain_context_and_question():
    msgs = build_messages("ما هو المبلغ؟", [{"text": "Gesamtbetrag 500 EUR", "doc_id": "d1", "score": 0.9}])
    assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
    assert "Gesamtbetrag 500 EUR" in msgs[-1]["content"] and "ما هو المبلغ؟" in msgs[-1]["content"]


def test_chunks_are_numbered():
    chunks = [{"text": "a", "doc_id": "x", "score": 1.0}, {"text": "b", "doc_id": "y", "score": 0.5}]
    content = build_messages("q", chunks)[-1]["content"]
    assert "[1]" in content and "[2]" in content and content.index("[1]") < content.index("[2]")


def test_system_prompt_rules():
    sys = build_messages("q", [])[0]["content"].lower()
    assert "only" in sys and "same language as the question" in sys
