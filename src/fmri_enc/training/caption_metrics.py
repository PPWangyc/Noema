"""Caption metrics for the fMRI->caption decoding direction (4M text path).

Self-contained, dependency-free implementations of the standard image-
captioning metrics (no ``pycocoevalcap`` / ``nltk`` -- the cluster env is
offline-only), plus an mpnet-based **semantic retrieval** metric that
stands in for CLIP text-image retrieval (we have no text-aligned image
encoder cached, but ``all-mpnet-base-v2`` -- the same model whose vocab we
tokenize with -- is cached, so we retrieve generated captions against the
reference captions in sentence-embedding space).

Two metric families:

* **Text overlap** (``text_caption_metrics``): BLEU-1..4 (cumulative,
  brevity-penalised, multi-reference), ROUGE-L (LCS F-measure), and
  CIDEr-D -- the coco-caption ``cider_scorer`` calculation (tf-idf
  over 1..4-grams, document frequency across the reference images, length
  penalty sigma=6, x10). Sanity: candidate == reference -> BLEU/ROUGE ~1.

* **Semantic retrieval** (``semantic_retrieval_metrics``): embed each
  generated caption + each image's reference centroid with mpnet (mean-
  pooled, L2-normalised), then over the test pool report cosine
  similarity to the matching image and R@1/5/10 + median rank of
  generated-caption -> own-image retrieval (the offline CLIP-retrieval
  analog).

All functions take **already-detokenised strings**. ``_tok`` retains the
project's lowercase ASCII alphanumeric regex tokenizer, which is NOT Stanford
PTB tokenization. CIDEr-D agrees with the author implementation when given the
same tokenized strings; scores are not automatically comparable with official
COCO evaluations using a different tokenizer. Historical text scores retain
their tokenizer and formula; semantic retrieval now uses uniform tie outcomes.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from fmri_enc.training.metrics import cosine_similarity_matrix, retrieval_outcomes


CAPTION_TOKENIZER = "lowercase-ascii-alnum-regex-v1"
CAPTION_SCORER_VERSION = "cider-d-coco-regex-v1;semantic-cosine-uniform-ties-v2"
CIDER_D_REFERENCE_SOURCE = (
    "https://raw.githubusercontent.com/tylin/coco-caption/master/"
    "pycocoevalcap/cider/cider_scorer.py")
# Author source checked on 2026-09-06; fixture tests pin its numerical results.
CIDER_D_REFERENCE_SHA256 = (
    "13e222f84e82d74b606d6afdb97d225bebddc6d1c7ee063f196d6d1ed931c6b2")


def _validated_caption_pairs(cands, refs_list):
    """Require one generated string and valid reference group per image."""
    if isinstance(cands, str) or isinstance(refs_list, str):
        raise ValueError("caption inputs must be sequences, not single strings")
    cands, refs_list = list(cands), list(refs_list)
    if not cands or len(cands) != len(refs_list):
        raise ValueError("caption candidates/references must be non-empty and aligned")
    if not all(isinstance(cand, str) for cand in cands):
        raise ValueError("every generated caption must be a string")
    references = []
    for refs in refs_list:
        if isinstance(refs, str):
            raise ValueError("each image needs a sequence of reference captions")
        refs = list(refs)
        if not refs or not all(isinstance(ref, str) and ref.strip() for ref in refs):
            raise ValueError("each image needs at least one non-empty reference caption")
        references.append(refs)
    return cands, references

# ── tokenisation ──────────────────────────────────────────────────────
_PUNCT = re.compile(r"[^a-z0-9 ]+")
_WS = re.compile(r"\s+")


def _tok(text):
    """Lowercase, drop punctuation, collapse whitespace -> list[str]."""
    t = _PUNCT.sub(" ", str(text).lower())
    t = _WS.sub(" ", t).strip()
    return t.split() if t else []


def canonical_caption_reference_tokens(refs_list):
    """Return the exact per-image reference multisets seen by the scorer.

    CIDEr-D is invariant to reference ordering within an image, but not to
    duplicate references or token changes.  This canonical form therefore
    sorts token tuples while retaining duplicates.  Image order is preserved.
    It is suitable for proving scorer-level reference equivalence when two
    artifacts serialize punctuation or whitespace differently.
    """
    if isinstance(refs_list, str):
        raise ValueError("caption references must be a sequence of reference groups")
    canonical = []
    for refs in refs_list:
        if isinstance(refs, str):
            raise ValueError("each image needs a sequence of reference captions")
        refs = list(refs)
        if not refs or not all(isinstance(ref, str) and ref.strip() for ref in refs):
            raise ValueError("each image needs at least one non-empty reference caption")
        canonical.append(tuple(sorted(tuple(_tok(ref)) for ref in refs)))
    if not canonical:
        raise ValueError("caption references must be non-empty")
    return tuple(canonical)


def _ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


# ── BLEU (cumulative, multi-reference, Papineni brevity penalty) ──────
def compute_bleu(cands, refs_list, max_n=4):
    """Corpus BLEU-1..max_n. ``cands``: list[str]; ``refs_list``:
    list[list[str]] (>=1 reference per candidate). Returns
    ``{"Bleu_1":..,"Bleu_4":..}`` (cumulative, uniform weights, BP)."""
    clipped = [0] * max_n          # summed clipped n-gram matches
    total = [0] * max_n            # summed candidate n-grams
    c_len = r_len = 0
    for cand, refs in zip(cands, refs_list):
        cw = _tok(cand)
        rws = [_tok(r) for r in refs]
        c_len += len(cw)
        # reference length closest to candidate length (ties -> shorter)
        r_len += min((len(r) for r in rws),
                     key=lambda rl: (abs(rl - len(cw)), rl))
        for n in range(1, max_n + 1):
            cand_ng = Counter(_ngrams(cw, n))
            if not cand_ng:
                continue
            max_ref = Counter()
            for rw in rws:
                rc = Counter(_ngrams(rw, n))
                for g, ct in rc.items():
                    if ct > max_ref[g]:
                        max_ref[g] = ct
            for g, ct in cand_ng.items():
                clipped[n - 1] += min(ct, max_ref[g])
                total[n - 1] += ct
    # modified precisions (tiny smoothing so a single empty order != -inf)
    precis = []
    for n in range(max_n):
        precis.append((clipped[n] + 1e-9) / (total[n] + 1e-9))
    bp = 1.0 if c_len > r_len else math.exp(1 - r_len / max(c_len, 1e-9))
    out = {}
    log_acc = 0.0
    for n in range(max_n):
        log_acc += math.log(max(precis[n], 1e-12))
        out[f"Bleu_{n + 1}"] = bp * math.exp(log_acc / (n + 1))
    return out


# ── ROUGE-L (LCS F-measure, multi-reference take-max) ────────────────
def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def compute_rouge_l(cands, refs_list, beta=1.2):
    """Mean sentence-level ROUGE-L F (LCS); per candidate take the best
    reference. ``beta`` weights recall (coco uses 1.2)."""
    scores = []
    for cand, refs in zip(cands, refs_list):
        cw = _tok(cand)
        best = 0.0
        for r in refs:
            rw = _tok(r)
            l = _lcs(cw, rw)
            if l == 0:
                continue
            p, rec = l / len(cw), l / len(rw)
            f = ((1 + beta ** 2) * p * rec) / (rec + beta ** 2 * p + 1e-12)
            best = max(best, f)
        scores.append(best)
    return float(np.mean(scores)) if scores else 0.0


# ── CIDEr-D (port of coco-caption cider_scorer; n=4, sigma=6) ─────────
def _cook(words, n=4):
    """words -> dict ngram(tuple)->count for orders 1..n."""
    counts = defaultdict(int)
    for k in range(1, n + 1):
        for g in _ngrams(words, k):
            counts[g] += 1
    return counts


def compute_cider(cands, refs_list, n=4, sigma=6.0, *, return_per_image=False):
    """CIDEr-D over the corpus. Document frequency is computed on THIS
    reference set (standard coco protocol), using CAPTION_TOKENIZER.

    With ``return_per_image=True``, return ``(mean, scores)``. Per-image scores
    retain the whole reference corpus's IDF, so averaging a resampled score
    array gives uncertainty conditional on that fixed reference corpus.
    """
    cands, refs_list = _validated_caption_pairs(cands, refs_list)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("CIDEr n must be a positive integer")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("CIDEr sigma must be finite and positive")
    crefs = [[_cook(_tok(r), n) for r in refs] for refs in refs_list]
    ctest = [_cook(_tok(c), n) for c in cands]
    # document frequency: #images whose references contain the ngram
    df = defaultdict(float)
    for refs in crefs:
        for g in {g for ref in refs for g in ref}:
            df[g] += 1
    ref_len = math.log(max(len(crefs), 1))

    def vec(cnts):
        v = [defaultdict(float) for _ in range(n)]
        norm = [0.0] * n
        length = 0
        for g, tf in cnts.items():
            d = math.log(max(1.0, df[g]))
            k = len(g) - 1
            v[k][g] = tf * (ref_len - d)
            norm[k] += v[k][g] ** 2
            if k == 1:
                length += tf
        return v, [math.sqrt(x) for x in norm], length

    def sim(vh, vr, nh, nr, lh, lr):
        delta = lh - lr
        val = np.zeros(n)
        for k in range(n):
            for g, vhg in vh[k].items():
                val[k] += min(vhg, vr[k][g]) * vr[k][g]
            if nh[k] and nr[k]:
                val[k] /= (nh[k] * nr[k])
            val[k] *= math.exp(-(delta ** 2) / (2 * sigma ** 2))
        return val

    scores = []
    for test, refs in zip(ctest, crefs):
        vh, nh, lh = vec(test)
        s = np.zeros(n)
        for ref in refs:
            vr, nr, lr = vec(ref)
            s += sim(vh, vr, nh, nr, lh, lr)
        s = np.mean(s) / max(len(refs), 1) * 10.0
        scores.append(s)
    scores = np.asarray(scores, dtype=np.float64)
    mean = float(np.mean(scores))
    return (mean, scores) if return_per_image else mean


def text_caption_metrics(cands, refs_list, *, return_per_image=False):
    """BLEU-1..4, ROUGE_L and CIDEr-D with the project's regex tokenizer.

    Default is a numeric summary dict. With ``return_per_image=True``, return
    ``(summary, {"CIDEr": scores})`` for fixed-reference primary-score replay.
    BLEU is a corpus metric and is not represented by sentence-level means.
    """
    cands, refs_list = _validated_caption_pairs(cands, refs_list)
    out = compute_bleu(cands, refs_list)
    out["ROUGE_L"] = compute_rouge_l(cands, refs_list)
    out["CIDEr"], cider_scores = compute_cider(
        cands, refs_list, return_per_image=True)
    return (out, {"CIDEr": cider_scores}) if return_per_image else out


# ── mpnet semantic retrieval (offline CLIP-retrieval analog) ─────────
class MpnetEmbedder:
    """Sentence embeddings via cached ``all-mpnet-base-v2`` (mean-pool +
    L2-norm, the sentence-transformers recipe). Offline; lazy-loaded."""

    def __init__(self, name="sentence-transformers/all-mpnet-base-v2",
                 device=None, max_len=64):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_len = max_len

    @property
    def torch(self):
        return self._torch

    def encode(self, texts, batch_size=128):
        torch = self._torch
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = [t if t else "." for t in texts[i:i + batch_size]]
            enc = self.tok(chunk, padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt").to(self.device)
            with torch.no_grad():
                hid = self.model(**enc).last_hidden_state      # (B,T,H)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (hid * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            out.append(emb.cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 768), np.float32)


def semantic_retrieval_metrics(gen_texts, refs_list, embedder, ks=(1, 5, 10), *,
                               return_per_image=False):
    """Generated-caption -> own-image retrieval in mpnet space.

    Each image's reference centroid = mean of its reference-caption
    embeddings (L2-normalised). Score generated caption ``i`` against all
    image centroids; report cosine sim to the matching image, R@k of the
    matching image, and median midrank. Uniform tie-breaking is shared with
    image retrieval; this is MPNet text-to-reference-centroid retrieval, not
    CLIP image-text alignment. With ``return_per_image=True``, return
    ``(summary, {"sbert_sim": ..., "rank": ..., "R@k": ...})`` arrays.
    """
    gen_texts, refs_list = _validated_caption_pairs(gen_texts, refs_list)
    ks = tuple(ks)
    gen = np.asarray(embedder.encode(gen_texts), dtype=np.float64)  # (N,H)
    # Encode ALL references in ONE batched pass (not one call per image),
    # then mean-pool each image's refs into an L2-normalised centroid.
    flat, counts = [], []
    for refs in refs_list:
        flat.extend(refs)
        counts.append(len(refs))
    emb = np.asarray(embedder.encode(flat), dtype=np.float64)  # (sum counts,H)
    if (gen.ndim != 2 or gen.shape[0] != len(gen_texts) or gen.shape[1] == 0
            or emb.shape != (len(flat), gen.shape[1])):
        raise ValueError("caption embedder returned inconsistent image/reference shapes")
    if not np.isfinite(emb).all():
        raise ValueError("caption embeddings must contain only finite values")
    cent = np.zeros_like(gen)
    off = 0
    for i, c in enumerate(counts):
        cent[i] = emb[off:off + c].mean(0)
        off += c
    sims = cosine_similarity_matrix(gen, cent)                   # (N,N)
    N = len(gen)
    diag = np.diag(sims)
    outcomes = retrieval_outcomes(sims, ks)
    out = {"sbert_sim_mean": float(diag.mean()),
           "median_rank": float(np.median(outcomes["rank"])),
           "n_images": int(N)}
    per_image = {"sbert_sim": diag.copy(), "rank": outcomes["rank"]}
    for k in ks:
        per_image[f"R@{k}"] = outcomes[f"top{k}"]
        out[f"R@{k}"] = float(outcomes[f"top{k}"].mean())
    return (out, per_image) if return_per_image else out


# ── self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    refs = [["a dog runs on the beach", "a dog running along a beach"],
            ["two cats sleep on a couch", "a pair of cats sleeping"]]
    perfect = ["a dog runs on the beach", "two cats sleep on a couch"]
    wrong = ["a car drives down the street", "an airplane in the sky"]
    print("perfect:", {k: round(v, 3) for k, v in
                       text_caption_metrics(perfect, refs).items()})
    print("wrong:  ", {k: round(v, 3) for k, v in
                       text_caption_metrics(wrong, refs).items()})
    assert text_caption_metrics(perfect, refs)["Bleu_1"] > 0.9
    assert text_caption_metrics(perfect, refs)["CIDEr"] > \
        text_caption_metrics(wrong, refs)["CIDEr"]
    print("caption_metrics self-test PASSED")
