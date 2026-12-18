from experiments.qa import evaluate_qa, qa_messages, run
from experiments.retrieval import TfidfRetriever

CORPUS = {"c1": "Berlin ist die Hauptstadt Deutschlands.", "c2": "Die Stadt hat 3,7 Millionen Einwohner."}
QUERIES = [{"id": "q1", "question": "Hauptstadt Deutschlands?", "answers": ["Berlin"], "context_id": "c1"},
           {"id": "q2", "question": "Wie viele Einwohner?", "answers": ["3,7 Millionen"], "context_id": "c2"}]


class Oracle:
    """Answers with the gold span if it is visible in the prompt, otherwise 'unknown'."""

    def __init__(self):
        self.prompts = []

    def generate(self, messages, max_new_tokens=32):
        text = messages[-1]["content"]
        self.prompts.append(text)
        for q in QUERIES:
            if q["question"] in text and CORPUS[q["context_id"]] in text:
                return q["answers"][0]
        return "unknown"


def test_closed_book_prompt_has_no_context():
    msgs = qa_messages("Wer?", None)
    assert "Context" not in msgs[-1]["content"] and "Wer?" in msgs[-1]["content"]


def test_oracle_context_gives_full_score():
    g = Oracle()
    res = evaluate_qa(g, QUERIES, CORPUS, mode="oracle", answer_lang="de")
    assert res["em"] == 1.0 and res["f1"] == 1.0 and res["n"] == 2


def test_closed_book_cannot_see_context():
    res = evaluate_qa(Oracle(), QUERIES, CORPUS, mode="closed-book", answer_lang="de")
    assert res["em"] == 0.0


def test_rag_uses_retrieved_passages():
    r = TfidfRetriever().fit(list(CORPUS), list(CORPUS.values()))
    res = evaluate_qa(Oracle(), QUERIES, CORPUS, mode="rag", retriever=r, k=1, answer_lang="de")
    assert res["em"] == 1.0 and res["retrieval_hit"] == 1.0


def test_run_with_fakes(tmp_path):
    loader = lambda q, c, split="test", limit=None: (QUERIES, CORPUS)
    df = run(str(tmp_path), pairs=[("de", "de")], generators={"oracle": Oracle}, loader=loader,
             retriever_factory=TfidfRetriever)
    assert set(df["mode"]) == {"closed-book", "rag", "oracle"}
    assert (tmp_path / "qa_results.csv").exists() and (tmp_path / "qa_predictions.jsonl").exists()


def test_closed_book_asks_for_answer_language():
    msgs = qa_messages("ما هي عاصمة ألمانيا؟", None, answer_lang="de")
    assert "Answer in German" in msgs[-1]["content"]


def test_closed_book_evaluation_passes_context_language():
    g = Oracle()
    evaluate_qa(g, QUERIES[:1], CORPUS, mode="closed-book", answer_lang="en")
    assert "Answer in English" in g.prompts[0]
