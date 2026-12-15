"""Shared helpers: file I/O, metrics, word-vector embeddings and figure style."""
import json
import re
import warnings
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from gensim.corpora import Dictionary  # noqa: E402
from gensim.models.coherencemodel import CoherenceModel  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import accuracy_score, adjusted_rand_score, cohen_kappa_score, f1_score  # noqa: E402

from config import INTERIM, OUT, PRIVATE  # noqa: E402

warnings.filterwarnings("ignore")
for d in (INTERIM, OUT / "tables", OUT / "figures"):
    d.mkdir(parents=True, exist_ok=True)


# ---- I/O ---------------------------------------------------------------------
def read(name):
    """De-identified intermediate table from data/interim (private)."""
    return pd.read_csv(INTERIM / f"{name}.csv", dtype={"tid": str}, keep_default_na=False)


def write(df, name, index=False):
    df.to_csv(INTERIM / f"{name}.csv", index=index)


def table(df, name, index=True, best=None, skip=()):
    """Save an aggregate table to outputs/tables as .csv and .md.

    best: {column: "max" | "min"} -> best value in bold and ↑/↓ in the header; rows in `skip` (baselines) never bold.
    """
    df.to_csv(OUT / "tables" / f"{name}.csv", index=index)
    if best is None:
        return df
    d = df if index else df.set_index(df.columns[0])
    win = {c: d.drop(index=[r for r in skip if r in d.index])[c].astype(float).agg("idxmax" if b == "max" else "idxmin")
           for c, b in best.items()}
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) and not np.isnan(v) else ("—" if isinstance(v, float) else str(v))  # noqa: E731
    head = [f"{c} {'↑' if best.get(c) == 'max' else '↓' if best.get(c) == 'min' else ''}".strip() for c in d.columns]
    lines = [f"| {d.index.name or ''} | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
    for i, row in d.iterrows():
        cells = [f"**{fmt(v)}**" if win.get(c) == i else fmt(v) for c, v in row.items()]
        lines.append(f"| {i} | " + " | ".join(cells) + " |")
    (OUT / "tables" / f"{name}.md").write_text("\n".join(lines) + "\n")
    return df


def save_results(section, values):
    """Merge key numbers into outputs/results.json (every number the report cites)."""
    p = OUT / "results.json"
    allres = json.loads(p.read_text()) if p.exists() else {}
    allres[section] = json.loads(json.dumps(values, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    p.write_text(json.dumps(allres, indent=1))


def load_names():
    return json.loads((PRIVATE / "deid_names.json").read_text())


def analysis_set():
    """The 201 answers with an NMF topic; a leftover name is masked before embedding (data/private, '_late_mask')."""
    T = read("analysis_set")
    for tok, names in load_names().get("_late_mask", {}).items():
        for n in names:
            T["clean"] = T.clean.str.replace(rf"\b{re.escape(n)}\b", tok, regex=True)
            T["textA"] = T.textA.str.replace(rf"\b{re.escape(n.lower())}\b", "", regex=True).str.split().str.join(" ")
    T["n_words"] = T.clean.str.split().str.len()
    return T


# ---- metrics -------------------------------------------------------------------
def top_words(components, vocab, n=10, absval=False):
    W = np.abs(components) if absval else components
    return [list(vocab[np.argsort(-row)[:n]]) for row in W]


class Coherence:
    """c_v / NPMI of topic top words, measured on a tokenized reference corpus."""

    def __init__(self, texts, topn=10):
        self.texts, self.topn, self.dic = texts, topn, Dictionary(texts)

    def __call__(self, topics, measure="c_v"):
        topics = [[w for w in t if w in self.dic.token2id] for t in topics]
        return CoherenceModel(topics=[t for t in topics if len(t) > 1], texts=self.texts, dictionary=self.dic,
                              coherence=measure, topn=self.topn).get_coherence()


def diversity(topics):
    words = [w for t in topics for w in t]
    return len(set(words)) / len(words)


def jaccard_stability(runs):
    """Mean best-match Jaccard overlap of topic top words between every pair of runs."""
    return float(np.mean([np.mean([max(len(set(a) & set(b)) / len(set(a) | set(b)) for b in tb) for a in ta])
                          for ta, tb in combinations(runs, 2)]))


def ari_stability(label_runs):
    return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(label_runs, 2)]))


def scores(y, pred, labels, name):
    y, pred = pd.Series(y).reset_index(drop=True), pd.Series(pred).reset_index(drop=True)
    return dict(method=name, n=len(y), accuracy=accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, labels=labels, average="macro", zero_division=0), kappa=cohen_kappa_score(y, pred))


# ---- word-vector embeddings (BERTopic + zero-shot) ---------------------------------------
class WordVectors:
    """IDF-weighted mean of spaCy word vectors per answer; plain mean for label descriptions."""

    def __init__(self, nlp, texts):
        self.nlp = nlp
        tv = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True).fit(texts)
        self.idf = dict(zip(tv.get_feature_names_out(), tv.idf_))

    def vec(self, w):
        return self.nlp.vocab[w].vector

    def docs(self, texts):
        out = []
        for t in texts:
            ws = [w for w in t.split() if self.nlp.vocab[w].has_vector]
            out.append(np.average([self.vec(w) for w in ws], axis=0, weights=[self.idf.get(w, 1) for w in ws]))
        return np.vstack(out)

    def describe(self, text):
        return np.mean([self.vec(w) for w in text.split() if self.nlp.vocab[w].has_vector], 0)


# ---- figures: IEEE widths, >= 9 pt, readable in grayscale ------------------------------------------
DARK, MID, LIGHT, INK = "#1F3B73", "#D9822B", "#B8B8B8", "#222222"
STYLE = {"NMF": (DARK, "o", "-"), "LDA": (MID, "s", "--"), "LSA": ("#7A7A7A", "^", ":")}
COL, PAGE = 3.5, 7.16
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "savefig.bbox": "tight"})


def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=300)
    plt.close(fig)
