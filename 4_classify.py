"""Step 4: COM-B and sentiment classification, scored against the hand labels (RQ2).

Zero-shot (no training examples): each label gets a short description (config.py); answers and descriptions
  are embedded with the same spaCy lg word vectors, centered, and each answer takes the most similar label.
  NLI zero-shot (bart-large-mnli) is added if run_hf_models.py has written data/hf/nli_*.csv.
Sentiment models: VADER; SST-2 DistilBERT with a neutral cutoff of 0.75; emotion BERT grouped into pos/neu/neg
  (both from data/hf/sst2_emotion.csv, written by run_hf_models.py).
Evaluation: accuracy, macro-F1, Cohen's kappa vs labels/hand_labels.csv (one reader) and a majority baseline;
  agreement (NMI) between all topic models.

out: data/interim/predictions.csv; outputs/tables/eval_*, model_agreement_nmi; figures; results.json
"""
import numpy as np
import pandas as pd
import spacy
from sklearn.metrics import confusion_matrix
from sklearn.metrics import normalized_mutual_info_score as NMI
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config as C
from common import COL, WordVectors, analysis_set, plt, read, save_results, savefig, scores, table, write

T = analysis_set()
H = pd.read_csv(C.LABELS / "hand_labels.csv").rename(columns={"sentiment": "hand_sent", "comb": "hand_comb"})
T = T.merge(H, on="segment_id").merge(read("bertopic"), on="segment_id")
assert len(T) == len(H) == 201

# ---- zero-shot by embedding similarity ----------------------------------------------------------
wv = WordVectors(spacy.load(C.SPACY_LG, exclude=["tagger", "parser", "ner", "lemmatizer", "attribute_ruler"]), T.textA)
E = np.load(C.INTERIM / "emb_spacy_lg.npy")
X = E - E.mean(0)


def zero_shot(labels):
    P = np.vstack([wv.describe(d) - E.mean(0) for d in labels.values()])
    sim = (X / np.linalg.norm(X, axis=1, keepdims=True)) @ (P / np.linalg.norm(P, axis=1, keepdims=True)).T
    return np.array(list(labels))[sim.argmax(1)]


T["zs_comb"], T["zs_sent"] = zero_shot(C.COMB), zero_shot(C.SENTIMENT)
for i, alt in enumerate(C.COMB_ALTERNATIVES, 1):
    T[f"zs_comb_alt{i}"] = zero_shot(alt)
for task, col in [("comb", "nli_comb"), ("sentiment", "nli_sent")]:
    if (C.HF / f"nli_{task}.csv").exists():
        T[col] = pd.read_csv(C.HF / f"nli_{task}.csv").set_index("segment_id").loc[T.segment_id].idxmax(axis=1).values

# ---- sentiment models ----------------------------------------------------------------------------
va = SentimentIntensityAnalyzer()
comp = T.clean.map(lambda t: va.polarity_scores(t)["compound"])
T["vader"] = np.where(comp >= C.VADER_CUTOFF, "pos", np.where(comp <= -C.VADER_CUTOFF, "neg", "neu"))
HF = (C.HF / "sst2_emotion.csv").exists()
if HF:
    R = pd.read_csv(C.HF / "sst2_emotion.csv").set_index("segment_id").loc[T.segment_id].reset_index()
    T["sst2_label"], T["sst2_score"] = R.sst2_label.values, R.sst2_score.values
    T["sst2"] = np.where(R.sst2_score >= C.SST2_NEUTRAL_CUTOFF, R.sst2_label, "neu")
    emo = R.filter(like="emo_")
    top = emo.idxmax(axis=1).str[4:]
    T["top_emotion"] = top.values
    T["emotion"] = np.where(emo.max(axis=1) >= C.EMOTION_MIN_SCORE, top.map(C.EMOTION_TO_SENT), "neu")
else:
    print("SST-2 / emotion skipped: data/hf/sst2_emotion.csv not found (run run_hf_models.py)")
write(T[["segment_id"] + [c for c in T if c.startswith(("zs_", "nli_", "vader", "sst2", "emotion", "top_emotion"))]], "predictions")

# ---- evaluation vs hand labels -----------------------------------------------------------------------
def baseline(y, labels):
    maj = y.value_counts().idxmax()
    return {**scores(y, [maj] * len(y), labels, f'Majority class ("{maj}")'), "kappa": 0.0}


cmb = T.hand_comb != "N"                                     # COM-B scored on answers labeled C, O or M
y, L3 = T.hand_comb[cmb], ["C", "O", "M"]
rows = [baseline(y, L3), scores(y, T.zs_comb[cmb], L3, "Zero-shot, word vectors"),
        scores(y, T.zs_comb_alt1[cmb], L3, "Zero-shot, other wording 1"), scores(y, T.zs_comb_alt2[cmb], L3, "Zero-shot, other wording 2")]
if "nli_comb" in T:
    rows.append(scores(y, T.nli_comb[cmb], L3, "Zero-shot NLI (bart-large-mnli)"))
ev_comb = pd.DataFrame(rows).set_index("method")
table(ev_comb.round(3), "eval_comb", best={"accuracy": "max", "macro_f1": "max", "kappa": "max"}, skip=[ev_comb.index[0]])

y, S3 = T.hand_sent, ["pos", "neu", "neg"]
rows = [baseline(y, S3), scores(y, T.zs_sent, S3, "Zero-shot, word vectors"), scores(y, T.vader, S3, "VADER")]
if "nli_sent" in T:
    rows.append(scores(y, T.nli_sent, S3, "Zero-shot NLI (bart-large-mnli)"))
if HF:
    pol = y != "neu"
    rows += [scores(y, T.sst2, S3, "SST-2 DistilBERT + neutral cutoff"), scores(y, T.emotion, S3, "Emotion BERT, grouped"),
             scores(y[pol], T.sst2_label[pol], ["pos", "neg"], "SST-2, positive/negative answers only")]
ev_sent = pd.DataFrame(rows).set_index("method")
table(ev_sent.round(3), "eval_sentiment", best={"accuracy": "max", "macro_f1": "max", "kappa": "max"},
      skip=[ev_sent.index[0], "SST-2, positive/negative answers only"])
print(ev_comb.round(2).to_string(), "\n\n", ev_sent.round(2).to_string())

res = dict(comb=ev_comb.to_dict(orient="index"), sentiment=ev_sent.to_dict(orient="index"), comb_n=int(cmb.sum()),
           hand_sent=T.hand_sent.value_counts().to_dict(), hand_comb=T.hand_comb.value_counts().to_dict(),
           motivation_read_as_capability=int(((T.hand_comb == "M") & (T.zs_comb == "C")).sum()))
if HF:   # main SST-2 error: neutral answers read as negative; how many hedge?
    hedge = T.clean.str.contains(r"\b(i guess|maybe|probably|kind of|sort of|i don'?t know|not sure)\b", case=False)
    neu = T.hand_sent == "neu"
    res.update(neutral_read_negative=int((neu & (T.sst2 == "neg")).sum()), neutral_total=int(neu.sum()),
               hedge_share_neutral_to_negative=hedge[neu & (T.sst2 == "neg")].mean(),
               hedge_share_neutral_to_positive=hedge[neu & (T.sst2 == "pos")].mean(), joy_top=int((T.top_emotion == "joy").sum()))

# ---- agreement between topic models (same 201 answers) -----------------------------------------------
assign = {"k-means": T.cluster, "LDA": T.lda_topic, "NMF": T.nmf_topic, "LSA": T.lsa_topic,
          "BERTopic (word vec.)": T.bertopic_spacy_lg, "BERTopic (RoBERTa)": T.bertopic_spacy_trf, "interview": T.tid}
nmi = pd.DataFrame([[NMI(assign[a], assign[b]) for b in assign] for a in assign], index=list(assign), columns=list(assign))
table(nmi.round(3), "model_agreement_nmi")
res["nmi"] = nmi.round(3).to_dict()
save_results("classification", res)

cm = confusion_matrix(T.hand_comb[cmb], T.zs_comb[cmb], labels=L3)
fig, ax = plt.subplots(figsize=(COL, 2.7))
ax.imshow(cm, cmap="Greys")
names = ["Capability", "Opportunity", "Motivation"]
ax.set_xticks(range(3), names, rotation=20, ha="right"); ax.set_yticks(range(3), names)
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.55 else "black")
ax.set(xlabel="zero-shot prediction", ylabel="hand label", title=f"Zero-shot COM-B (κ = {ev_comb.kappa.iloc[1]:.2f}, n = {cmb.sum()})")
ax.spines[:].set_visible(False)
savefig(fig, "confusion_comb")
