"""Step 3: BERTopic with different document embeddings (RQ1).

Embeddings: spaCy en_core_web_lg IDF-weighted word vectors (selected), spaCy RoBERTa (en_core_web_trf,
mean-pooled, centered), and MiniLM if run_hf_models.py has written data/hf/minilm_embeddings.npy.
UMAP -> HDBSCAN -> class-based TF-IDF, 5 seeds each. Besides coherence and stability, each clustering is
compared (NMI) with things that are not topics (interview, answer length) and with the NMF topics.

out: data/interim/bertopic.csv, emb_spacy_lg.npy; outputs/tables/bertopic_*; figure; results.json
"""
import numpy as np
import pandas as pd
import spacy
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI
from umap import UMAP

import config as C
from common import (COL, DARK, LIGHT, MID, Coherence, WordVectors, analysis_set, diversity, jaccard_stability, plt,
                    save_results, savefig, table, write)

T = analysis_set()
coh = Coherence(T.textA.str.split().tolist(), C.TOPN)
B = C.BERTOPIC
skip = ["tagger", "parser", "ner", "lemmatizer", "attribute_ruler"]

embeddings = {"spacy_lg": WordVectors(spacy.load(C.SPACY_LG, exclude=skip), T.textA).docs(T.textA)}
np.save(C.INTERIM / "emb_spacy_lg.npy", embeddings["spacy_lg"])
trf = spacy.load(C.SPACY_TRF, exclude=skip)
E = np.vstack([d._.trf_data.last_hidden_layer_state.data.mean(0) for d in trf.pipe(T.clean, batch_size=8)])
embeddings["spacy_trf"] = E - E.mean(0)                     # raw RoBERTa vectors share one direction
if (C.HF / "minilm_embeddings.npy").exists():
    order = pd.read_csv(C.HF / "minilm_segment_ids.csv").segment_id.tolist()
    embeddings["minilm"] = np.load(C.HF / "minilm_embeddings.npy")[[order.index(s) for s in T.segment_id]]
else:
    print("MiniLM skipped (run run_hf_models.py on a computer with Hugging Face access to add it)")


def fit(emb, size, seed):
    m = BERTopic(umap_model=UMAP(**B["umap"], random_state=seed), vectorizer_model=CountVectorizer(min_df=1), top_n_words=C.TOPN,
                 hdbscan_model=HDBSCAN(min_cluster_size=size, prediction_data=True, **B["hdbscan"]))
    t, _ = m.fit_transform(T.textA.tolist(), emb)
    return m, np.array(t)


def words(m, t):
    return [[w for w, _ in m.get_topic(k) if w in coh.dic.token2id] for k in sorted(set(t)) if k != -1]


LABEL = {"spacy_lg": "BERTopic (word vectors)", "spacy_trf": "BERTopic (RoBERTa)", "minilm": "BERTopic (MiniLM)"}
length = pd.qcut(T.n_words, 4, labels=False)
rows, fits = [], {}
for name, emb in embeddings.items():
    runs = [fit(emb, B["min_cluster_size"][name], s) for s in range(B["seeds"])]
    m, t = fits[name] = runs[0]
    w = words(m, t)
    rows.append(dict(model=LABEL[name], topics=len(w), outliers=(t == -1).mean(), c_v=coh(w), npmi=coh(w, "c_npmi"), diversity=diversity(w),
                     stability_words=jaccard_stability([words(*r) for r in runs]),
                     stability_ari=np.mean([ARI(runs[i][1], runs[j][1]) for i in range(len(runs)) for j in range(i + 1, len(runs))]),
                     nmi_nmf=NMI(T.nmf_topic, t), nmi_interview=NMI(T.tid, t), nmi_length=NMI(length, t)))
comp = table(pd.DataFrame(rows).set_index("model").round(4), "bertopic_comparison")
print(comp.round(2).T.to_string())

m, t = fits[B["selected"]]
info = [dict(topic=r.Topic, answers=r.Count, top_words=", ".join(r.Representation[:8]),
             main_nmf_topics="; ".join(f"{k} ({v})" for k, v in T[t == r.Topic].nmf_name.value_counts().head(3).items()))
        for _, r in m.get_topic_info().iterrows()]
table(pd.DataFrame(info), "bertopic_topics", index=False)
write(T[["segment_id"]].assign(**{f"bertopic_{k}": v[1] for k, v in fits.items()}), "bertopic")
W = np.load(C.INTERIM / "nmf_W.npy")
srt = np.sort(W, 1)[:, ::-1]
mixed = srt[:, 1] >= C.NMF["mixed_ratio"] * srt[:, 0]
save_results("bertopic", dict(comparison=comp.to_dict(orient="index"), mixed_share_outliers=mixed[t == -1].mean(),
                              mixed_share_assigned=mixed[t != -1].mean()))

fig, ax = plt.subplots(figsize=(COL, 2.3))
cols, x = ["nmi_nmf", "nmi_interview", "nmi_length"], np.arange(3)
w = 0.8 / len(comp)
for i, (name, r) in enumerate(comp.iterrows()):
    ax.bar(x + (i - (len(comp) - 1) / 2) * w, r[cols].values, w, color=[DARK, MID, LIGHT][i], hatch=["", "///", ".."][i],
           edgecolor="white", label=name.replace("BERTopic ", ""))
ax.set_xticks(x, ["NMF topics", "interview", "answer length"])
ax.set(ylabel="NMI with BERTopic clusters", title="What BERTopic clusters follow")
ax.legend(frameon=False)
savefig(fig, "bertopic_what_clusters_follow")
