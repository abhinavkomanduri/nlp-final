"""Step 5: synthesis and report tables (RQ1 x RQ2), plus a privacy check.

- COM-B component and sentiment by NMF topic and by speaker (hand labels; SST-2 for comparison)
- case-document candidates for the Synthesis section (private file: contains answer text)
- report tables: unsupervised results and classifier results (best in bold, ↑ / ↓), workflow figure
- checks that report quotes are verbatim and that no private name appears in outputs/ or labels/

out: outputs/tables/{comb_by_topic, sentiment_by_topic, sentiment_by_speaker, table_unsupervised, table_classifiers}
     outputs/figures/{comb_by_topic, sentiment_by_topic, workflow}; data/interim/case_candidates.csv (private)
"""
import json
import re

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr

import config as C
from common import COL, DARK, INK, MID, PAGE, Coherence, analysis_set, diversity, load_names, plt, read, save_results, savefig, table, write

T = analysis_set().merge(pd.read_csv(C.LABELS / "hand_labels.csv"), on="segment_id").merge(read("predictions"), on="segment_id")
T = T.merge(read("bertopic"), on="segment_id")
T["speaker"] = T.role.map({"TEEN": "Teen", "FAMILY": "Parent"})
HF = "sst2" in T
share = lambda by, col, cols: pd.crosstab(T[by], T[col], normalize="index").reindex(columns=cols, fill_value=0)  # noqa: E731

# ---- COM-B x topic and speaker ---------------------------------------------------------------------
cmb = share("nmf_name", "comb", ["C", "O", "M", "N"])
cmb["dominant"] = cmb[["C", "O", "M"]].idxmax(axis=1)
cmb["answers"] = T.nmf_name.value_counts()
cmb = table(cmb.sort_values(["dominant", "O"], ascending=[True, False]).round(3), "comb_by_topic")
by_speaker = pd.crosstab(T.speaker[T.comb != "N"], T.comb[T.comb != "N"], normalize="index")[["C", "O", "M"]]

# ---- sentiment x topic and speaker -------------------------------------------------------------------
S3 = ["pos", "neu", "neg"]
sent = pd.concat({"hand": share("nmf_name", "sentiment", S3)} | ({"SST-2": share("nmf_name", "sst2", S3)} if HF else {}), axis=1)
sent = table(sent.sort_values(("hand", "pos")).round(3), "sentiment_by_topic")
spk = table(pd.concat({"hand": share("speaker", "sentiment", S3)} | ({"SST-2": share("speaker", "sst2", S3)} if HF else {}), axis=1).round(3),
            "sentiment_by_speaker")
print(cmb.to_string(), "\n\n", sent.to_string(), "\n\n", spk.to_string())
net = lambda who: sent[(who, "pos")] - sent[(who, "neg")]  # noqa: E731
save_results("synthesis", dict(comb_by_speaker=by_speaker.round(3).to_dict(), dominant_comb_by_topic=cmb.dominant.to_dict(),
                               positive_by_speaker={f"{w}, {s}": spk.loc[s, (w, "pos")] for w in spk.columns.levels[0] for s in spk.index},
                               rho_topic_net_sentiment_hand_vs_sst2=spearmanr(net("hand"), net("SST-2"))[0] if HF else None))

# ---- case-document candidates (choose 3-5 for the Synthesis section) -------------------------------------
W = np.load(C.INTERIM / "nmf_W.npy")
T["weight"] = W.max(1)
srt = np.sort(W, 1)[:, ::-1]
T["mixed"] = srt[:, 1] >= C.NMF["mixed_ratio"] * srt[:, 0]
picks = []
for topic, dom in cmb.dominant.items():
    picks.append(T[(T.nmf_name == topic) & (T.comb == dom) & (T.zs_comb == dom)].nlargest(1, "weight").assign(reason=f"typical: {topic} = {dom}"))
picks.append(T[(T.comb == "M") & (T.zs_comb == "C")].nlargest(2, "weight").assign(reason="zero-shot error: motivation read as capability"))
if HF:
    picks.append(T[(T.sentiment == "neu") & (T.sst2 == "neg")].nlargest(2, "sst2_score").assign(reason="SST-2 error: neutral read as negative"))
picks.append(T[T.mixed & (T.bertopic_spacy_lg == -1)].nlargest(1, "n_words").assign(reason="mixed answer (two NMF topics), BERTopic outlier"))
cases = pd.concat(picks).drop_duplicates("segment_id")
write(cases[["segment_id", "reason", "speaker", "nmf_name", "comb", "zs_comb", "sentiment"] + (["sst2"] if HF else []) + ["clean"]], "case_candidates")
print(f"\n{len(cases)} case-document candidates -> data/interim/case_candidates.csv (private)")

# ---- report tables -------------------------------------------------------------------------------------
R = json.loads((C.OUT / "results.json").read_text())
km, tm, cl = R["kmeans"], R["topic_models"], R["classification"]
coh = Coherence(read("topic_corpus").textA.str.split().tolist(), C.TOPN)
rows = [dict(model=f"k-means (k = {km['k']})", c_v=coh(km["top10"]), npmi=coh(km["top10"], "c_npmi"), diversity=diversity(km["top10"]),
             stability_words=km["stability_words"], stability_ari=km["stability_ari"], human=km["accurate_clusters"] / km["k"],
             internal=f"silhouette {km['silhouette']:.2f}")]
for m, k, internal in [("lda", C.LDA["k"], lambda d: f"perplexity {d['perplexity']:.0f}"),
                       ("nmf", C.NMF["k"], lambda d: f"recon. error {d['recon_error']:.1f}"),
                       ("lsa", C.LSA_K, lambda d: f"expl. variance {tm['lsa_explained_variance']:.2f}")]:
    d = tm[m]
    rows.append(dict(model=f"{m.upper()} (k = {k})", c_v=d["c_v"], npmi=d["npmi"], diversity=d["diversity"], stability_words=d.get("stability_words", np.nan),
                     stability_ari=d.get("stability_ari", np.nan), human=d.get("human_clear", np.nan), internal=internal(d)))
for name, d in R["bertopic"]["comparison"].items():
    rows.append(dict(model=name, c_v=d["c_v"], npmi=d["npmi"], diversity=d["diversity"], stability_words=d["stability_words"],
                     stability_ari=d["stability_ari"], human=np.nan, internal=f"outliers {d['outliers']:.0%}"))
uns = pd.DataFrame(rows).set_index("model")
nmi_key = {"BERTopic (word vectors)": "BERTopic (word vec.)", "BERTopic (RoBERTa)": "BERTopic (RoBERTa)"}
uns["nmi_interview"] = [cl["nmi"]["interview"].get(nmi_key.get(m, m.split(" (")[0]), np.nan) for m in uns.index]
table(uns, "table_unsupervised", best={"c_v": "max", "npmi": "max", "diversity": "max", "stability_words": "max",
                                       "stability_ari": "max", "human": "max", "nmi_interview": "min"})
clf = pd.concat([pd.DataFrame(cl["comb"]).T.assign(task="COM-B"), pd.DataFrame(cl["sentiment"]).T.assign(task="sentiment")])
clf.index = [f"{t}: {m}" for t, m in zip(clf.task, clf.index)]
clf = clf[["n", "accuracy", "macro_f1", "kappa"]].astype(float).astype({"n": int})
for task in ("COM-B", "sentiment"):
    sub = clf[clf.index.str.startswith(task)]
    table(sub, f"table_classifiers_{task.lower().replace('-', '')}", best={"accuracy": "max", "macro_f1": "max", "kappa": "max"},
          skip=[i for i in sub.index if "Majority" in i or "only" in i])
print("\n", uns.round(2).to_string())

# ---- figures -----------------------------------------------------------------------------------
M = cmb[["C", "O", "M", "N"]].values * 100
fig, ax = plt.subplots(figsize=(COL, 2.9))
ax.imshow(M, cmap="Greys", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(4), ["Capability", "Opportunity", "Motivation", "None"], rotation=20)
ax.set_yticks(range(len(cmb)), [f"{t} ({n})" for t, n in cmb.answers.items()])
for i in range(M.shape[0]):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 50 else "black")
ax.set_title("COM-B by NMF topic (% of answers, hand labels)")
ax.spines[:].set_visible(False)
savefig(fig, "comb_by_topic")

panels = ["hand"] + (["SST-2"] if HF else [])
fig, axes = plt.subplots(1, len(panels), figsize=(PAGE if HF else COL, 2.9), sharey=True, squeeze=False)
for ax, who in zip(axes[0], panels):
    neg, pos = sent[(who, "neg")] * 100, sent[(who, "pos")] * 100
    ax.barh(sent.index, -neg, color=MID, hatch="///", edgecolor="white", label="negative")
    ax.barh(sent.index, pos, color=DARK, label="positive")
    for i, (n, p) in enumerate(zip(neg, pos)):
        ax.text(-n - 2, i, f"{n:.0f}", ha="right", va="center", fontsize=8)
        ax.text(p + 2, i, f"{p:.0f}", va="center", fontsize=8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set(xlim=(-95, 95), xlabel="% of the topic's answers", title="Hand labels" if who == "hand" else "SST-2 + neutral cutoff")
fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.2))
savefig(fig, "sentiment_by_topic")

d = R["data"]
fig, ax = plt.subplots(figsize=(PAGE, 3.7))
ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")


def box(x, y, w, h, title, body, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fill, ec=INK, lw=0.8))
    ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", weight="bold")
    ax.text(x + w / 2, y + h - 5.4, body, ha="center", va="top", linespacing=1.3)


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))


top, h, w, gap = 24, 27, 18.0, 2.2
xs = [0.4 + i * (w + gap) for i in range(5)]
for x, title, body, fill in [
        (xs[0], "1. Data", f"5 interviews\nteen + parent\n3 file formats\n{d['transcript_words']:,}\nwords", "white"),
        (xs[1], "2. Prepare", f"speaker roles\nde-identify\nsegment\nanswers\n{d['segments']} → {tm['analysis_set']}", "white"),
        (xs[2], "3. Explore", "k-means\nLDA · NMF\nLSA\nBERTopic", "#EEEEEE"),
        (xs[3], "4. Classify", "zero-shot\nCOM-B\nsentiment\nVADER · SST-2\nemotion", "#EEEEEE"),
        (xs[4], "5. Synthesize", "topics ×\nCOM-B ×\nsentiment\nteen vs parent\n4 cases", "white")]:
    box(x, top, w, h, title, body, fill)
box(xs[0], 0.8, 2 * w + gap, 19.5, "Human steps", "hand labels: sentiment, COM-B\ntopic ratings: clear / mixed\ncluster check: answer fits name")
box(xs[2], 0.8, 2 * w + gap, 19.5, "Evaluate", "cluster fit: silhouette (k-means)\ntopic quality: c_v, diversity,\nstability across seeds\nvs hand labels: accuracy, κ")
for i in range(4):
    arrow(xs[i] + w + 0.3, top + h / 2, xs[i + 1] - 0.3, top + h / 2)
for i in (2, 3):
    arrow(xs[i] + w / 2, top - 0.3, xs[i] + w / 2, 20.6)
arrow(xs[1] + w + 0.3, 10, xs[2] - 0.3, 10)
savefig(fig, "workflow")

# ---- checks: verbatim quotes, no private names in shareable files -------------------------------------
qf = C.PRIVATE / "quotes.txt"
if qf.exists():
    norm = lambda s: s.replace("’", "'").replace("‘", "'")  # noqa: E731
    raw = " ".join(norm(r) for r in read("segments").raw)
    quotes = [q for q in qf.read_text().splitlines() if q.strip()]
    missing = [q[:50] for q in quotes if norm(q) not in raw]
    print(f"quotes verbatim: {len(quotes) - len(missing)} of {len(quotes)}", missing or "")
names = {n for k, v in load_names().items() for n in (v if isinstance(v, list) else sum(v.values(), [])) if len(n) > 2}
leaks = [(str(f.relative_to(C.ROOT)), n[:2] + "…") for f in [*C.OUT.rglob("*"), *C.LABELS.rglob("*")] if f.is_file()
         and f.suffix in (".csv", ".md", ".json") for n in names if re.search(rf"\b{re.escape(n)}\b", f.read_text(errors="ignore"))]
print("privacy check:", "PASSED" if not leaks else f"FAILED {leaks}")
