"""All settings for the ExerciseRx-CP analysis in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"            # transcripts            (private, gitignored)
PRIVATE = ROOT / "data" / "private"    # deid_names.json, quotes (private, gitignored)
INTERIM = ROOT / "data" / "interim"    # de-identified text tables (private, gitignored)
HF = ROOT / "data" / "hf"              # Hugging Face model outputs (private, gitignored)
LABELS = ROOT / "labels"               # hand labels, keyed by segment_id (no text)
OUT = ROOT / "outputs"                 # tables, figures, results.json (aggregates only)

SEED = 0
TRANSCRIPTS = {
    "2.1": "ExRx-CP Study ID 2.1 Interview Transcript.docx",
    "2.2": "ExRx-CP Study ID 2.2 Interview Transcript.docx",
    "2.3": "ExRx-CP Study ID 2.3 Interview Transcript.docx",
    "2.4": "ExRx-CP Study ID 2.4 Interview Transcript.docx",
    "2.5": "ExRx-CP Study ID 2.5 transcript.pdf",
}

# ---- preprocessing ------------------------------------------------------------
SPACY_SM, SPACY_MD, SPACY_LG, SPACY_TRF = "en_core_web_sm", "en_core_web_md", "en_core_web_lg", "en_core_web_trf"
SPLIT_OVER_WORDS, CHUNK_WORDS, MERGE_TAIL_UNDER = 150, 100, 40   # long answers -> ~100-word chunks
MIN_WORDS, MIN_TERMS = 10, 3                                     # shorter answers are not analyzed
EXTRA_STOPWORDS = "help change tell set able nice depend give happen start example interesting fine".split()
TFIDF = dict(min_df=2, max_df=0.5, sublinear_tf=True)
COUNTS = dict(min_df=2, max_df=0.5)

# ---- unsupervised models --------------------------------------------------------
K_RANGE = range(4, 13)
KMEANS = dict(k=9, lsa_dims=10, n_init=50, n_init_sweep=10, seeds=8, accurate=0.70, partial=0.40)
LDA = dict(k=6, learning_method="batch", max_iter=200, doc_topic_prior=0.1, topic_word_prior=0.05, seeds=5)
NMF = dict(k=8, init="nndsvda", max_iter=1000, stability_seeds=8, stability_max_iter=2000, mixed_ratio=0.6)
LSA_K = 8
TOPN = 10
BERTOPIC = dict(umap=dict(n_neighbors=10, n_components=5, min_dist=0.0, metric="cosine"),
                hdbscan=dict(metric="euclidean", cluster_selection_method="eom"),
                min_cluster_size={"spacy_lg": 6, "spacy_trf": 5, "minilm": 6}, seeds=5, selected="spacy_lg")
SATURATION = dict(thresholds=(2, 3), base=3, run=2, new_max=0.05)   # Guest et al. (2020)

# Analyst topic names, checked against each topic's first top word (the run stops if a model changes)
KMEANS_NAME_RULES = [("reminder", "Reminders & phones"), ("phone", "Reminders & phones"), ("game", "Games"),
                     ("video", "Videos & app feedback"), ("year", "PT history & goals"), ("people", "Social & privacy"),
                     ("paper", "Home programs & paper"), ("home", "Home programs & paper"), ("help", "Will it help?"),
                     ("change", "Will it help?"), ("week", "Tracking weeks"), ("day", "How often")]
NMF_NAMES = {0: "Home exercise programs", 1: "Games", 2: "Weekly tracking", 3: "Videos & app",
             4: "Daily routine & streaks", 5: "Reminders", 6: "Social & honesty", 7: "PT history & goals"}
NMF_FIRST = {0: "exercise", 1: "game", 2: "week", 3: "video", 4: "day", 5: "reminder", 6: "people", 7: "year"}
LDA_NAMES = {0: "Devices teens carry", 1: "Fitting exercise into the week", 2: "Reminders and streaks vs paper",
             3: "Mixed: notifications + Angry Birds", 4: "Mixed: games + weekly goals", 5: "Videos for the home program"}
LDA_FIRST = {0: "school", 1: "exercise", 2: "reminder", 3: "exercise", 4: "week", 5: "video"}

# Human assessment: each topic's top words read and rated clear (one theme) or mixed (two or more)
RATINGS = {
    "lda": {4: "CMCM", 5: "MCCMM", 6: "CCCMMC", 8: "CCMCMCMC", 9: "MMMMCCMCM", 10: "MCMMCCMCMC"},
    "nmf": {6: "CCCMCC", 8: "CCCCCCMC", 10: "CCCCCCMCCM"},
}

# ---- classification ---------------------------------------------------------------
COMB = {"C": "able ability strength muscle stretch know learn understand correct form technique show",
        "O": "time schedule busy reminder phone school weekend tablet device cost free help",
        "M": "want motivation motivate fun enjoy reward goal streak game points badge compete"}
COMB_ALTERNATIVES = [   # robustness check: two other wordings
    {"C": "physical ability skill knowledge how to do exercise correctly", "O": "time place schedule reminder access support device cost",
     "M": "want desire enjoy reward goal habit motivation fun"},
    {"C": "body muscle strength able learn understand", "O": "time day week school phone reminder", "M": "motivate fun game goal reward want"}]
SENTIMENT = {"pos": "good great like love fun enjoy helpful nice easy happy awesome cool",
             "neg": "bad hate hard annoying boring difficult frustrating forget worse weird problem invasive",
             "neu": "usually week day time number schedule describe example thing kind"}
NLI = {"sentiment": ("The speaker feels {} about what they are describing.", {"pos": "positive", "neg": "negative", "neu": "neutral"}),
       "comb": ("This answer is about {}.", {"C": "being physically able to do the exercises or knowing how to do them",
                                             "O": "having the time, schedule, reminders, devices or help needed to exercise",
                                             "M": "wanting to exercise, enjoying it, or goals and rewards that keep them going"})}
VADER_CUTOFF = 0.05
SST2_NEUTRAL_CUTOFF = 0.75          # fixed in advance, not tuned
EMOTION_MIN_SCORE = 0.5
EMOTION_TO_SENT = {"joy": "pos", "love": "pos", "sadness": "neg", "anger": "neg", "fear": "neg", "surprise": "neu"}
HF_MODELS = {"sst2": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
             "emotion": "bhadresh-savani/bert-base-uncased-emotion",
             "minilm": "sentence-transformers/all-MiniLM-L6-v2", "nli": "facebook/bart-large-mnli"}
