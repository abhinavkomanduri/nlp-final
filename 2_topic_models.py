"""Step 2: k-means, LDA, NMF, LSA and saturation (RQ1, RQ3).

k-means : 224 analyzable answers, TF-IDF (1-2 grams) -> LSA 10 dims; k from silhouette, Davies-Bouldin and
          seed stability; every answer checked against its cluster's name (labels/kmeans_on_label.csv).
LDA/NMF/LSA: 206-answer topic-model corpus; k = 4-12 compared on c_v, NPMI, diversity, stability,
          perplexity (LDA), reconstruction error (NMF) and human clear/mixed ratings. Chosen: NMF 8, LDA 6, LSA 8.
Saturation: all 120 interview orderings (Guest et al., 2020).

out: data/interim/analysis_set.csv, nmf_W.npy (private); outputs/tables + figures; results.json
"""
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import normalize

import config as C
from common import (COL, DARK, INK, LIGHT, MID, PAGE, STYLE, Coherence, ari_stability, diversity, jaccard_stability, plt,
                    read, save_results, savefig, table, top_words, write)

# =========================== k-means ===========================
A = read("analyzable")
kc = C.KMEANS
tf = TfidfVectorizer(ngram_range=(1, 2), **C.TFIDF)
X = tf.fit_transform(A.trackA)
terms = np.array(tf.get_feature_names_out())
L = normalize(TruncatedSVD(kc["lsa_dims"], random_state=C.SEED).fit_transform(X))
L50 = normalize(TruncatedSVD(50, random_state=C.SEED).fit_transform(X))

rows = []
for rep, M in [("LSA-10", L), ("LSA-50", L50)]:
    for k in C.K_RANGE:
        labs = [KMeans(k, n_init=kc["n_init_sweep"], random_state=s).fit_predict(M) for s in range(kc["seeds"])]
        rows.append(dict(rep=rep, k=k, silhouette=silhouette_score(M, labs[0], metric="cosine"),
                         davies_bouldin=davies_bouldin_score(M, labs[0]), stability_ari=ari_stability(labs)))
km_sweep = table(pd.DataFrame(rows), "kmeans_sweep", index=False)

K = kc["k"]
lab = KMeans(K, n_init=kc["n_init"], random_state=C.SEED).fit_predict(L)
Xd = X.toarray()
distinct = lambda lb, c, M, v, n=8: list(v[np.argsort(-(M[lb == c].mean(0) - M.mean(0)))[:n]])  # noqa: E731
tops = {c: distinct(lab, c, Xd, terms) for c in range(K)}
names = {c: next((n for key, n in C.KMEANS_NAME_RULES if key in t[:5]), f"Cluster {c}") for c, t in tops.items()}
A["cluster"], A["cluster_name"] = lab, [names[c] for c in lab]
A["silhouette"] = silhouette_samples(L, lab, metric="cosine")

on = pd.read_csv(C.LABELS / "kmeans_on_label.csv")               # human check: answer fits its cluster's name
assert (A.set_index("segment_id").loc[on.segment_id, "cluster_name"].values == on.cluster_name.values).all(), \
    "clusters changed: re-check labels/kmeans_on_label.csv"
A["on_label"] = A.segment_id.isin(on.segment_id)
cl = A.groupby("cluster_name").agg(answers=("segment_id", "size"), teen=("role", lambda r: (r == "TEEN").sum()),
                                   interviews=("tid", "nunique"), fit=("on_label", "mean"), silhouette=("silhouette", "mean"))
cl["verdict"] = np.where(cl.fit >= kc["accurate"], "accurate", np.where(cl.fit >= kc["partial"], "partial", "inaccurate"))
cl["top_terms"] = pd.Series({names[c]: ", ".join(t) for c, t in tops.items()})
table(cl.sort_values("fit", ascending=False).round(3), "kmeans_clusters")

uni = np.array([" " not in t for t in terms])                    # unigram top words for the cross-model table
km_top10 = [distinct(lab, c, Xd[:, uni], terms[uni], 10) for c in range(K)]
seed_labs = [KMeans(K, n_init=kc["n_init_sweep"], random_state=s).fit_predict(L) for s in range(kc["seeds"])]
s9 = km_sweep[(km_sweep.rep == "LSA-10") & (km_sweep.k == K)].iloc[0]
save_results("kmeans", dict(k=K, silhouette=A.silhouette.mean(), davies_bouldin=s9.davies_bouldin, stability_ari=s9.stability_ari,
                            stability_words=jaccard_stability([[distinct(lb, c, Xd[:, uni], terms[uni], 10) for c in range(K)] for lb in seed_labs]),
                            on_label_share=A.on_label.mean(), accurate_clusters=int((cl.verdict == "accurate").sum()),
                            rho_silhouette_vs_fit=spearmanr(cl.silhouette, cl.fit)[0], top10=km_top10))

# =========================== LDA / NMF / LSA ===========================
D = read("topic_corpus")
texts = D.textA.str.split().tolist()
coh = Coherence(texts, C.TOPN)
cv = CountVectorizer(**C.COUNTS); Xc = cv.fit_transform(D.textA); vc = np.array(cv.get_feature_names_out())
tv = TfidfVectorizer(**C.TFIDF); Xt = tv.fit_transform(D.textA); vt = np.array(tv.get_feature_names_out())
lda_p = {k: v for k, v in C.LDA.items() if k not in ("k", "seeds")}
fit_lda = lambda k, s=0: LatentDirichletAllocation(k, random_state=s, **lda_p).fit(Xc)  # noqa: E731
fit_nmf = lambda k, s=0, init=C.NMF["init"]: NMF(k, init=init, random_state=s,  # noqa: E731
                                                  max_iter=C.NMF["max_iter"] if init == C.NMF["init"] else C.NMF["stability_max_iter"]).fit(Xt)
clear = lambda r: r.count("C") / len(r)  # noqa: E731

rows = []
for k in C.K_RANGE:
    print(f"  k = {k}", flush=True)
    lda_runs = [fit_lda(k, s) for s in range(C.LDA["seeds"])]
    lda_t = [top_words(m.components_, vc) for m in lda_runs]
    nmf_runs = [fit_nmf(k, s, "random") for s in range(C.NMF["stability_seeds"])]
    nmf = fit_nmf(k)
    for model, t, extra in [
        ("LDA", lda_t[0], dict(stability_words=jaccard_stability(lda_t), stability_ari=ari_stability([m.transform(Xc).argmax(1) for m in lda_runs]),
                               perplexity=np.mean([m.perplexity(Xc) for m in lda_runs[:3]]), human_clear=clear(C.RATINGS["lda"].get(k, "")) if k in C.RATINGS["lda"] else np.nan)),
        ("NMF", top_words(nmf.components_, vt), dict(stability_words=jaccard_stability([top_words(m.components_, vt) for m in nmf_runs]),
                                                     stability_ari=ari_stability([m.transform(Xt).argmax(1) for m in nmf_runs]),
                                                     recon_error=nmf.reconstruction_err_, human_clear=clear(C.RATINGS["nmf"][k]) if k in C.RATINGS["nmf"] else np.nan)),
        ("LSA", top_words(TruncatedSVD(k, random_state=0).fit(Xt).components_, vt, absval=True), {})]:
        rows.append(dict(model=model, k=k, c_v=coh(t), npmi=coh(t, "c_npmi"), diversity=diversity(t), **extra))
sweep = table(pd.DataFrame(rows), "topic_model_sweep", index=False)
print(sweep.round(3).to_string())

lda = fit_lda(C.LDA["k"])
nmf = fit_nmf(C.NMF["k"])
lsa = TruncatedSVD(C.LSA_K, random_state=C.SEED).fit(Xt)
lda_top, nmf_top = top_words(lda.components_, vc), top_words(nmf.components_, vt)
assert all(lda_top[t][0] == w for t, w in C.LDA_FIRST.items()), "LDA topics changed: re-read and rename in config.py"
assert all(nmf_top[t][0] == w for t, w in C.NMF_FIRST.items()), "NMF topics changed: re-read and rename in config.py"
W = nmf.transform(Xt)
D["lda_topic"], D["lsa_topic"], D["nmf_topic"] = lda.transform(Xc).argmax(1), np.abs(lsa.transform(Xt)).argmax(1), W.argmax(1)
D["nmf_name"] = D.nmf_topic.map(C.NMF_NAMES)
D = D.merge(A[["segment_id", "cluster", "cluster_name"]], on="segment_id")
keep = W.sum(1) > 0                                              # 5 answers have no weight on any NMF topic
T = D[keep].reset_index(drop=True)
write(T, "analysis_set")
np.save(C.INTERIM / "nmf_W.npy", W[keep])

table(pd.DataFrame({"name": pd.Series(C.NMF_NAMES), "top_words": [", ".join(t) for t in nmf_top], "answers": T.nmf_topic.value_counts().sort_index(),
                    "human": list(C.RATINGS["nmf"][C.NMF["k"]])}), "topics_nmf")
table(pd.DataFrame({"name": pd.Series(C.LDA_NAMES), "top_words": [", ".join(t) for t in lda_top], "answers": D.lda_topic.value_counts().sort_index(),
                    "human": list(C.RATINGS["lda"][C.LDA["k"]])}), "topics_lda")
by_role = pd.crosstab(T.nmf_name, T.role, normalize="columns")
shares = pd.DataFrame({"answers": T.nmf_name.value_counts(), "share": T.nmf_name.value_counts(normalize=True),
                       "teens": by_role.TEEN, "parents": by_role.FAMILY, "interviews": T.groupby("nmf_name").tid.nunique()})
table(shares.sort_values("share", ascending=False).round(3), "nmf_topic_shares")
srt = np.sort(W[keep], 1)[:, ::-1]
final = sweep.set_index(["model", "k"])
pick = lambda m, k: final.loc[(m, k)].dropna().to_dict()  # noqa: E731
save_results("topic_models", dict(
    analysis_set=len(T), vocabulary=len(vt), lda=pick("LDA", C.LDA["k"]), nmf=pick("NMF", C.NMF["k"]), lsa=pick("LSA", C.LSA_K),
    lsa_explained_variance=lsa.explained_variance_ratio_.sum(), nmf_top10=nmf_top, lda_top10=lda_top,
    adherence_share=shares.loc[["Daily routine & streaks", "Weekly tracking", "Reminders"], "share"].sum(),
    mixed_answer_share=(srt[:, 1] >= C.NMF["mixed_ratio"] * srt[:, 0]).mean()))

# =========================== saturation (RQ3) ===========================
ids = sorted(T.tid.unique())
curves, rows = {}, []
for th in C.SATURATION["thresholds"]:
    cur = []
    for order in permutations(ids):
        cnt = pd.Series(0, index=range(C.NMF["k"]))
        cum = []
        for t in order:
            cnt = cnt.add(T[T.tid == t].nmf_topic.value_counts(), fill_value=0)
            cum.append(int((cnt >= th).sum()))
        cur.append(cum)
    curves[th] = c = np.array(cur)
    b, r = C.SATURATION["base"], C.SATURATION["run"]
    rows.append(dict(threshold=th, **{f"after_{i + 1}": m for i, m in enumerate(c.mean(0).round(2))}, min_after_1=c.min(0)[0],
                     orderings_saturated=((c[:, b + r - 1] - c[:, b - 1]) / C.NMF["k"] <= C.SATURATION["new_max"]).mean()))
sat = table(pd.DataFrame(rows), "saturation", index=False)
save_results("saturation", sat.to_dict(orient="records"))
print(sat.to_string(index=False))

# =========================== figures ===========================
fig, ax = plt.subplots(1, 2, figsize=(PAGE, 2.4))
for rep, (c, m, ls) in [("LSA-10", STYLE["NMF"]), ("LSA-50", STYLE["LDA"])]:
    g = km_sweep[km_sweep.rep == rep]
    ax[0].plot(g.k, g.silhouette, marker=m, ls=ls, color=c, ms=4, label=rep)
    ax[1].plot(g.k, g.stability_ari, marker=m, ls=ls, color=c, ms=4, label=rep)
ax[0].set(title="k-means: silhouette (higher = tighter)", xlabel="number of clusters, k", ylabel="silhouette (cosine)")
ax[1].set(title="k-means: stability across 8 seeds", xlabel="number of clusters, k", ylabel="mean pairwise ARI")
for a in ax:
    a.axvline(K, color=LIGHT, ls="--", lw=1)
ax[1].legend(frameon=False)
savefig(fig, "kmeans_k_selection")

fig, ax = plt.subplots(figsize=(COL, 2.5))
for m in ["LSA", "LDA", "NMF"]:
    c, mk, ls = STYLE[m]
    g = sweep[sweep.model == m]
    ax.plot(g.k, g.c_v, marker=mk, ls=ls, color=c, ms=4, label=m)
ax.axvspan(C.NMF["k"] - 0.25, C.NMF["k"] + 0.25, color="#EEEEEE", zorder=0)
ax.set(title="Topic coherence by model and k", xlabel="number of topics, k", ylabel="coherence c_v (higher = better)")
ax.legend(frameon=False, ncol=3, loc="lower right")
savefig(fig, "coherence_by_k")

fig, ax = plt.subplots(1, 2, figsize=(PAGE, 2.4))
for a, m, k_sel in [(ax[0], "LDA", C.LDA["k"]), (ax[1], "NMF", C.NMF["k"])]:
    g = sweep[sweep.model == m].set_index("k")
    a.bar(g.index, g.human_clear * 100, color=LIGHT, width=0.55, label="topics rated clear (%)")
    a.plot(g.index, g.stability_words * 100, marker="o", color=DARK, ms=4, label="stability (% top-word overlap)")
    a.plot(g.index, g.c_v * 100, marker="s", ls="--", color=MID, ms=4, label="coherence c_v × 100")
    a.axvline(k_sel, color=INK, ls=":", lw=1)
    a.set(title=f"{m}: choosing k (chosen k = {k_sel})", xlabel="number of topics, k", ylim=(0, 100))
ax[0].set_ylabel("percent / score × 100")
ax[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
savefig(fig, "k_choice_lda_nmf")

fig, ax = plt.subplots(figsize=(COL, 3.0))
order = shares.sort_values("share").index
y = np.arange(len(order))
ax.barh(y + 0.2, shares.loc[order, "teens"] * 100, 0.4, color=DARK, label="teens")
ax.barh(y - 0.2, shares.loc[order, "parents"] * 100, 0.4, color=LIGHT, hatch="///", edgecolor="white", label="parents")
ax.set_yticks(y, order)
ax.set(title=f"NMF topics (k = {C.NMF['k']}), by speaker", xlabel="% of the group's answers (strongest topic)")
ax.legend(frameon=False, loc="lower right")
savefig(fig, "nmf_topic_shares")

fig, ax = plt.subplots(figsize=(COL, 2.4))
x = np.arange(1, 6)
ax.fill_between(x, curves[2].min(0), curves[2].max(0), color=DARK, alpha=0.15, label="range, threshold 2")
ax.plot(x, curves[2].mean(0), marker="o", color=DARK, ms=4, label="mean, threshold 2 answers")
ax.plot(x, curves[3].mean(0), marker="s", ls="--", color=MID, ms=4, label="mean, threshold 3 answers")
ax.set(ylim=(0, 8.5), xticks=x, title="Topic saturation over 120 interview orderings",
       xlabel="interviews added", ylabel="NMF topics found")
ax.legend(frameon=False, loc="lower right")
savefig(fig, "saturation")
