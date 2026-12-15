"""Step 1: transcripts -> de-identified answer segments -> preprocessed corpora + corpus statistics.

1. Convert the 5 transcripts (Word, WebVTT-in-Word, PDF) to text and parse speaker turns (INT / TEEN / FAMILY).
2. Replace names with role tokens from data/private/deid_names.json; strip transcription tags.
3. Segment: one speaker's answer to one interviewer question; drop the sonar sound test.
4. Preprocess: remove fillers, split answers > 150 words, Track A = spaCy lemmas of content words;
   answers under 10 words or with < 3 content words are left out (224 analyzable).
5. Topic-model corpus: drop relayed questions in 2.2, 13 extra stopwords, >= 3 content words (206).

out: data/interim/{turns,segments,analyzable,topic_corpus}.csv (private)
     outputs/tables/corpus_stats.csv, results.json["data"]
"""
import collections
import re
import shutil
import subprocess

import pandas as pd
import spacy

from common import load_names, save_results, table, write
from config import (CHUNK_WORDS, EXTRA_STOPWORDS, INTERIM, MERGE_TAIL_UNDER, MIN_TERMS, MIN_WORDS, RAW, SPACY_SM,
                    SPLIT_OVER_WORDS, TRANSCRIPTS)

log = collections.Counter()
nlp = spacy.load(SPACY_SM)

# ---- 1. text and speaker turns -------------------------------------------------------
INT = {"connie", "connie leibow", "david", "david bridges", "deborah grenard", "interviewer 1", "interviewer 2"}
TEEN = {"participant 1", "participant 4", "participant", "re"}       # "re:" is a typo for the teen in 2.4
FAM = {"family", "parent/guardian"}
LABEL = re.compile(r"^\s*([A-Z][A-Za-z0-9 /]{0,24}?)\s*:\s*(.*)$")
INLINE = re.compile(r"(Participant|Parent/Guardian|Interviewer 1|Interviewer 2)\s*:")


def to_text(path):
    if path.suffix == ".docx":
        if shutil.which("pandoc"):
            return subprocess.run(["pandoc", str(path), "-t", "plain", "--wrap=none"], capture_output=True, text=True, check=True).stdout
        import docx
        return "\n\n".join(p.text for p in docx.Document(path).paragraphs)
    if shutil.which("pdftotext"):
        return subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True).stdout
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages)


def role_of(label, tid):
    lab = label.lower().strip()
    if lab in INT:
        return "INT"
    if lab == "participant 2":           # in 2.2 this label holds the father's speech (the teen uses a device)
        return "FAMILY" if tid == "2.2" else "TEEN"
    return "TEEN" if lab in TEEN else "FAMILY" if lab in FAM else None


def parse(raw, tid):
    turns = []
    raw = raw.replace("\\>", ">").replace("\\!", "!").replace("\\[", "[").replace("\\]", "]")
    for line in raw.split("\n"):
        s = line.strip()
        if not s or re.fullmatch(r"\d+", s) or s == "WEBVTT" or s.startswith("oldParticipant") \
                or re.match(r"(Participant 2 Transcript|Exercise Rx-CP Transcript)", s):
            continue
        if "-->" in s:
            log["timestamps removed"] += 1
            continue
        if tid == "2.2" and re.match(r"^(Participant|Father|Not shown)\b", s) and not s.startswith("Participant 2:"):
            quoted = re.findall(r"[“\"]([^”\"]+)[”\"]", s)          # phrases the teen typed on the device
            if quoted:
                turns.append(["TEEN", " ".join(q.strip(" ,.") + "." for q in quoted)])
                log["2.2 typed answers recovered"] += 1
            continue
        m = LABEL.match(s)
        if m and role_of(m.group(1), tid):
            parts = INLINE.split(m.group(2))                         # 2.5 nests parent turns inside lines
            turns.append([role_of(m.group(1), tid), parts[0]])
            for i in range(1, len(parts), 2):
                turns.append([role_of(parts[i], tid), parts[i + 1]])
        elif turns:
            turns[-1][1] += " " + s                                    # wrapped caption line
    return turns


texts = {tid: to_text(RAW / f) for tid, f in TRANSCRIPTS.items()}
turns = pd.DataFrame([dict(tid=t, role=r, text=x.strip()) for t, raw in texts.items() for r, x in parse(raw, t)])

# ---- 2. de-identify ------------------------------------------------------------------
NAMES = load_names()
TAGS = re.compile(r"\[(crosstalk|inaudible|laughs?|laughter|clears throat|audio trails off|sound of disgust)[^\]]*\]", re.I)


def deid(t):
    for tok, names in NAMES.items():
        if tok.startswith("_"):
            continue
        for n in sorted(names, key=len, reverse=True):
            t, k = re.subn(r"\b" + re.escape(n) + r"\b", tok, t)
            log["identifiers replaced"] += k
    t = t.replace("[participant’s name]", "[TEEN]").replace("[family name]", "[PARENT]")
    return re.sub(r"\s+", " ", TAGS.sub(" ", t)).strip()


turns["text"] = turns.text.map(deid)
write(turns, "turns")
# leftover PERSON entities (games, athletes expected) go to a private file for a manual check, never printed
persons = collections.Counter(e.text for d in nlp.pipe(turns.text) for e in d.ents if e.label_ == "PERSON")
(INTERIM / "residual_person_entities.txt").write_text("\n".join(f"{n}\t{c}" for n, c in persons.most_common()))

# ---- 3. segment ------------------------------------------------------------------------
segs, ex = [], 0
for tid, g in turns.groupby("tid", sort=False):
    cur, question = {}, ""
    for _, row in g.iterrows():
        if row.role == "INT":
            if cur:
                segs += [dict(tid=tid, exchange=ex, role=r, question=question, raw=" ".join(t)) for r, t in cur.items()]
                cur, ex = {}, ex + 1
            question = row.text
        else:
            cur.setdefault(row.role, []).append(row.text)
    segs += [dict(tid=tid, exchange=ex, role=r, question=question, raw=" ".join(t)) for r, t in cur.items()]
    ex += 1
S = pd.DataFrame(segs)
sonar = (S.question.str.contains(r"sonar|chirp|hear (?:it|that|anything|the)|sound|the music|song|blank clip|audio", case=False)
         | S.raw.str.contains(r"chirp|cricket|sonar|hear the song|can hear", case=False))
log["sonar-test segments dropped"] = int(sonar.sum())
S = S[~sonar].copy()

# ---- 4. preprocess ------------------------------------------------------------------------
FILL = re.compile(r"\b(u+m+|u+h+|hmm+|mm+-?hmm+|mhm|erm)\b[,.]?", re.I)
STOP = set("""yeah yes okay ok oh gonna wanna gotta thing stuff lot get go do be have think know say mean like really just
maybe kind guess sure right well cool awesome good great actually pretty probably little bit time way want need make see
look feel try use come let thank alright huh wow sort teen parent pt interviewer person place""".split())


def normalize(t):
    t = re.sub(r"\b(you know|i mean)\b,?", " ", FILL.sub(" ", t), flags=re.I)
    prev = None
    while prev != t:                                                    # "like like like" -> "like"
        prev, t = t, re.sub(r"\b(\w+)(,?\s+\1\b)+", r"\1", t, flags=re.I)
    t = "".join(tok.text_with_ws for tok in nlp(t) if not (tok.lower_ == "like" and tok.pos_ != "VERB"))
    return re.sub(r"\s+", " ", t).strip(" ,")


def track_a(t):
    return " ".join(tok.lemma_.lower() for tok in nlp(t) if tok.pos_ in ("NOUN", "VERB", "ADJ", "PROPN") and tok.is_alpha
                    and not tok.is_stop and len(tok) > 2 and tok.lemma_.lower() not in STOP)


S["clean"] = S.raw.map(normalize)
S["n_words"] = S.clean.str.split().str.len()
rows = []
for _, r in S.iterrows():                                              # split long answers at sentence ends
    if r.n_words <= SPLIT_OVER_WORDS:
        rows.append(r.to_dict())
        continue
    buf = []
    for sent in (s.text for s in nlp(r.clean).sents):
        buf.append(sent)
        if len(" ".join(buf).split()) >= CHUNK_WORDS:
            rows.append({**r.to_dict(), "clean": " ".join(buf)})
            buf = []
    if buf and rows[-1]["exchange"] == r.exchange and len(" ".join(buf).split()) < MERGE_TAIL_UNDER:
        rows[-1]["clean"] += " " + " ".join(buf)
    elif buf:
        rows.append({**r.to_dict(), "clean": " ".join(buf)})
S = pd.DataFrame(rows).reset_index(drop=True)
S["n_words"] = S.clean.str.split().str.len()
S["trackA"] = S.clean.map(track_a)
S["minimal"] = (S.n_words < MIN_WORDS) | (S.trackA.str.split().str.len() < MIN_TERMS)
chunk = S.groupby(["tid", "exchange", "role"]).cumcount()                 # stable ids, e.g. 2.1_005_T0
S.insert(0, "segment_id", [f"{t}_{e:03d}_{r[0]}{c}" for t, e, r, c in zip(S.tid, S.exchange, S.role, chunk)])
write(S, "segments")
A = S[~S.minimal].reset_index(drop=True)
write(A, "analyzable")

# ---- 5. topic-model corpus ----------------------------------------------------------------
relayed = (A.tid == "2.2") & (A.role == "FAMILY") & A.clean.str.contains(r"\?")   # father repeating the question
D = A[~relayed].copy()
D["textA"] = D.trackA.str.split().map(lambda ws: " ".join(w for w in ws if w not in EXTRA_STOPWORDS))
D = D[D.textA.str.split().str.len() >= MIN_TERMS].reset_index(drop=True)
write(D, "topic_corpus")

# ---- corpus statistics (Methods) --------------------------------------------------------------
def stats(name, t):
    c, w = t.str.len(), t.str.split().str.len()
    return dict(corpus=name, documents=len(t), chars_mean=c.mean(), chars_median=c.median(), chars_sd=c.std(),
                words_mean=w.mean(), words_median=w.median(), words_sd=w.std(), words_total=w.sum())


st = pd.DataFrame([stats("Transcripts (all speakers, after parsing)", turns.groupby("tid").text.apply(" ".join)),
                   stats("Transcripts (teen + parent only)", turns[turns.role != "INT"].groupby("tid").text.apply(" ".join)),
                   stats("All answer segments", S.clean), stats("Analyzable answers (k-means)", A.clean),
                   stats("Topic-model corpus", D.clean), stats("Topic-model corpus, content words", D.textA),
                   stats("Topic-model corpus, teens", D[D.role == "TEEN"].clean),
                   stats("Topic-model corpus, parents", D[D.role == "FAMILY"].clean)]).set_index("corpus").round(1)
table(st, "corpus_stats")
summary = dict(transcript_words=int(sum(len(t.split()) for t in texts.values())), segments=len(S), analyzable=len(A),
               relayed_questions_removed=int(relayed.sum()), topic_corpus=len(D), **log)
save_results("data", summary)
print(st.to_string(), "\n", summary)
