import json

import pandas as pd

ocr = pd.read_csv("results/ocr/ocr_summary.csv")
ner = pd.read_csv("results/ner/ner_results.csv")
ret = pd.read_csv("results/retrieval/retrieval_results.csv")
qa = pd.read_csv("results/qa/qa_results.csv")
L = ["ar", "de", "en"]

d = {"ocr": {e: {**{l: round(float(g[g.lang == l].cer.iloc[0]), 3) for l in L},
                 "sec": round(float(g.seconds.mean()), 1)} for e, g in ocr.groupby("engine")}}
m = ner[ner.train_lang == "ar+de+en"]
d["ner"] = {k: {l: round(float(g[g.test_lang == l].f1.iloc[0]), 3) for l in L} for k, g in m.groupby("model")}
z = ner[ner.train_lang.str.contains("zero")]
d["ner_zero"] = {k: {l: round(float(g[g.test_lang == l].f1.iloc[0]), 3) for l in L} for k, g in z.groupby("model")}
r = ret.groupby(["retriever", "cross_lingual"])[["recall@1", "recall@5", "mrr@10"]].mean()
d["ret"] = {k: {"same": round(float(r.loc[(k, False), "mrr@10"]), 3), "cross": round(float(r.loc[(k, True), "mrr@10"]), 3),
                "cross_r5": round(float(r.loc[(k, True), "recall@5"]), 3)} for k in ret.retriever.unique()}
q = qa.groupby(["model", "mode"]).f1.mean()
d["qa"] = {k: {mo: round(float(q[(k, mo)]), 3) for mo in ["closed-book", "rag", "oracle"]} for k in qa.model.unique()}
d["qa_hit"] = round(float(qa[qa["mode"] == "rag"].retrieval_hit.mean()), 3)
b = ret[ret.retriever == "BGE-M3"]["recall@1"]
d["bge_r1_range"] = [round(float(b.min()), 2), round(float(b.max()), 2)]
aa = ret[(ret.q_lang == "ar") & (ret.c_lang == "ar")].set_index("retriever")["mrr@10"]
d["bm25_ar"] = [round(float(aa["BM25"]), 2), round(float(aa["BM25 + AR stem"]), 2)]
d["qa_n"] = int(qa.n.max())
d["qa_answers"] = int(qa.n.sum())
d["ocr_pages"] = int(pd.read_csv("results/ocr/ocr_per_document.csv").doc.nunique())
d["ocr_per_lang"] = int(pd.read_csv("results/ocr/ocr_per_document.csv").groupby("lang").doc.nunique().max())
json.dump(d, open("docs/slides_data.json", "w"), indent=1)
print(json.dumps(d)[:600])
