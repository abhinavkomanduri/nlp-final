"""Optional: run the Hugging Face models on a computer that can reach huggingface.co (about 2.5 GB download).

    pip install transformers torch sentence-transformers contractions
    python run_hf_models.py                    # after 1_prepare_data.py and 2_topic_models.py
    python 3_bertopic.py && python 4_classify.py && python 5_synthesis.py

Writes data/hf/ (private): sst2_emotion.csv (SST-2 + emotion), minilm_embeddings.npy + minilm_segment_ids.csv,
nli_comb.csv and nli_sentiment.csv (bart-large-mnli zero-shot). Models run locally; text never leaves the computer.
"""
import sys

import numpy as np
import pandas as pd
from transformers import pipeline

import config as C
from common import analysis_set

T = analysis_set()
C.HF.mkdir(parents=True, exist_ok=True)
todo = sys.argv[1:] or ["sentiment", "minilm", "nli"]

if "sentiment" in todo:      # same preprocessing as the class SentimentAnalysis example
    import contractions
    docs = T.clean.str.lower().map(contractions.fix).str.replace(r"[@#$&!*\[\]]", "", regex=True).tolist()
    out = pd.DataFrame({"segment_id": T.segment_id})
    r = pipeline("sentiment-analysis", model=C.HF_MODELS["sst2"])(docs, truncation=True, batch_size=16)
    out["sst2_label"], out["sst2_score"] = [x["label"].lower()[:3] for x in r], [x["score"] for x in r]
    for i, e in enumerate(pipeline("text-classification", model=C.HF_MODELS["emotion"])(docs, top_k=None, truncation=True, batch_size=16)):
        for d in e:
            out.loc[i, f"emo_{d['label']}"] = d["score"]
    out.to_csv(C.HF / "sst2_emotion.csv", index=False)
    print("SST-2 + emotion done")

if "minilm" in todo:
    from sentence_transformers import SentenceTransformer
    np.save(C.HF / "minilm_embeddings.npy", SentenceTransformer(C.HF_MODELS["minilm"]).encode(T.clean.tolist(), normalize_embeddings=True))
    T[["segment_id"]].to_csv(C.HF / "minilm_segment_ids.csv", index=False)
    print("MiniLM done")

if "nli" in todo:
    zs = pipeline("zero-shot-classification", model=C.HF_MODELS["nli"])
    for task, (template, labels) in C.NLI.items():
        key = {v: k for k, v in labels.items()}
        res = zs(T.clean.tolist(), candidate_labels=list(labels.values()), hypothesis_template=template, batch_size=8)
        R = pd.DataFrame([{key[l]: s for l, s in zip(o["labels"], o["scores"])} for o in res])
        R.insert(0, "segment_id", T.segment_id.values)
        R.to_csv(C.HF / f"nli_{task}.csv", index=False)
        print(f"NLI {task} done")
