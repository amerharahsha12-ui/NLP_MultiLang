import random

from experiments.ner import BiLSTMCRFTagger, CRFTagger, align_labels, crf_features, evaluate_tags

PEOPLE = ["Anna", "Omar", "Lukas", "Sara", "أحمد", "ليلى"]
PLACES = ["Berlin", "Amman", "Paris", "عمان", "بغداد"]


def toy(n, seed):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        p, c = rnd.choice(PEOPLE), rnd.choice(PLACES)
        if rnd.random() < 0.5:
            out.append({"tokens": [p, "lives", "in", c, "."], "tags": ["B-PER", "O", "O", "B-LOC", "O"]})
        else:
            out.append({"tokens": ["يسكن", p, "في", c], "tags": ["O", "B-PER", "O", "B-LOC"]})
    return out


def test_crf_features():
    f = crf_features(["Omar", "lives", "in", "Berlin"], 3)
    assert f["word.lower"] == "berlin" and f["word.istitle"] and f["suffix3"] == "lin"
    assert f["-1:word.lower"] == "in" and f["EOS"]
    assert crf_features(["Omar", "x"], 0)["BOS"]


def test_crf_learns_toy_task():
    tagger = CRFTagger().fit(toy(150, 1))
    test = toy(40, 2)
    assert evaluate_tags([s["tags"] for s in test], tagger.predict([s["tokens"] for s in test]))["f1"] > 0.9


def test_bilstm_crf_learns_toy_task():
    tagger = BiLSTMCRFTagger(epochs=15, batch_size=16, device="cpu").fit(toy(200, 3))
    test = toy(40, 4)
    pred = tagger.predict([s["tokens"] for s in test])
    assert all(len(p) == len(s["tokens"]) for p, s in zip(pred, test))
    assert evaluate_tags([s["tags"] for s in test], pred)["f1"] > 0.9


def test_bilstm_handles_unknown_words():
    tagger = BiLSTMCRFTagger(epochs=2, device="cpu").fit(toy(20, 5))
    assert len(tagger.predict([["Zzyzx", "unknownword"]])[0]) == 2


def test_align_labels_first_subtoken_only():
    label2id = {"O": 0, "B-PER": 1, "I-PER": 2}
    word_ids = [None, 0, 0, 1, None]  # [CLS] Om ##ar lives [SEP]
    assert align_labels(word_ids, ["B-PER", "O"], label2id) == [-100, 1, -100, 0, -100]


def test_train_app_model_uses_all_languages(monkeypatch, tmp_path):
    import experiments.ner as ner

    calls = {}

    def fake_train(model_name, train, eval_sets, out_dir, epochs, save):
        calls.update(model=model_name, n=len(train), langs=set(eval_sets), out=out_dir, save=save)
        return {l: {"f1": 0.9} for l in eval_sets}

    monkeypatch.setattr(ner, "train_transformer", fake_train)
    loader = lambda lang, split, limit=None: toy(10 if split == "train" else 4, hash(lang) % 100)
    res = ner.train_app_model(str(tmp_path / "m"), n_train=10, loader=loader)
    assert calls["save"] and calls["n"] == 30 and calls["langs"] == {"ar", "de", "en"}
    assert calls["model"] == "xlm-roberta-base" and res["ar"]["f1"] == 0.9
