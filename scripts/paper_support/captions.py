"""Reference alignment used by the Noema paper caption scorer."""

import csv
import subprocess
from pathlib import Path
import re
import unicodedata


def _norm(text):
    return re.sub(r"[^a-z0-9 ]", "", " ".join(str(text).lower().split()))


def _fold(text):
    """ASCII-folded, lowercase alphanumerics only (spacing/punctuation-free)."""
    ascii_text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", ascii_text.lower())


def raw_human_references(csv_path):
    """``{image_name: [human captions in caption_idx order]}`` from a captions CSV."""
    refs = {}
    with open(csv_path, newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source"] == "human":
                refs.setdefault(row["image_name"], []).append((int(row["caption_idx"]), row["caption"]))
    return {name: [caption for _, caption in sorted(pairs)] for name, pairs in refs.items()}


def align_raw_references(prediction_rows, raw_refs):
    """Swap each row's saved (tokenizer-decoded) refs for the raw human text.

    Fails closed unless every image has as many raw as saved refs and each
    saved ref, folded by :func:`_fold`, equals or is a prefix of (truncation)
    the raw ref at the same position. Returns ``(references, counts)``.
    """
    references, counts = {}, {"identical": 0, "saved_truncated": 0}
    for row in prediction_rows:
        image_id = str(row["image_id"])
        raw, saved = raw_refs.get(image_id), list(row["refs"])
        if raw is None or len(raw) != len(saved):
            raise ValueError(f"{image_id}: {len(saved)} saved refs but "
                             f"{0 if raw is None else len(raw)} raw human refs")
        for kept, original in zip(saved, raw):
            kept_f, original_f = _fold(kept), _fold(original)
            if kept_f == original_f:
                counts["identical"] += 1
            elif kept_f and original_f.startswith(kept_f):
                counts["saved_truncated"] += 1
            else:
                raise ValueError(f"{image_id}: saved ref {kept!r} does not match raw {original!r}")
        references[image_id] = raw
    return references, counts


def brainhub_image_ids(prediction_rows, brainhub_refs, *, min_overlap=2):
    """Map BrainHub keys ``"0".."981"`` to our NSD TEST image IDs.

    Matching uses the reference captions saved with each prediction row: each
    BrainHub entry must have a unique best-overlapping image with at least
    ``min_overlap`` identical (case/punctuation-normalized) captions, the map
    must be injective, and it must follow our sorted image-ID order (BrainHub
    keeps the MindEye1 test order). Returns a list indexed by BrainHub key.
    """
    ours = [(str(row["image_id"]), {_norm(r) for r in row["refs"]}) for row in prediction_rows]
    keys = sorted(brainhub_refs, key=int)
    if keys != [str(i) for i in range(len(keys))]:
        raise ValueError("BrainHub reference keys must be consecutive integers from 0")
    mapped = []
    for key in keys:
        refs = {_norm(r) for r in brainhub_refs[key]}
        scores = sorted(((len(refs & theirs), image_id) for image_id, theirs in ours), reverse=True)
        if scores[0][0] < min_overlap or (len(scores) > 1 and scores[1][0] == scores[0][0]):
            raise ValueError(f"BrainHub entry {key} has no unique reference match: {scores[:2]}")
        mapped.append(scores[0][1])
    if len(set(mapped)) != len(mapped):
        raise ValueError("BrainHub entries map to repeated image IDs")
    if mapped != sorted(mapped):
        raise ValueError("BrainHub order does not follow sorted NSD image IDs")
    return mapped


def read_references(dataset, path):
    import json

    if dataset == "vif":
        return raw_human_references(path)
    with path.open() as stream:
        return json.load(stream)


def tokenize(captions):
    """Run the COCO tokenizer's bundled Stanford jar without a writable install."""
    from pycocoevalcap.tokenizer import ptbtokenizer

    jar = Path(ptbtokenizer.__file__).with_name(ptbtokenizer.STANFORD_CORENLP_3_4_1_JAR)
    lines = [caption.replace("\n", " ") for group in captions.values() for caption in group]
    result = subprocess.run(
        ["java", "-cp", str(jar), "edu.stanford.nlp.process.PTBTokenizer", "-preserveLines", "-lowerCase"],
        input="\n".join(lines) + "\n", text=True, encoding="utf-8", stdout=subprocess.PIPE, check=True,
    )
    tokens = result.stdout.split("\n")
    if tokens.pop() or len(tokens) != len(lines):
        raise ValueError("Stanford PTBTokenizer returned an unexpected number of lines")
    filtered = iter(" ".join(w for w in line.rstrip().split(" ") if w not in ptbtokenizer.PUNCTUATIONS)
                    for line in tokens)
    return {key: [next(filtered) for _ in group] for key, group in captions.items()}


def score_caption_rows(dataset, rows, ids, reference_source):
    from pycocoevalcap.cider.cider import Cider

    predictions = {str(r["image_id"]): r["gen"] for r in rows}
    if len(rows) != len(predictions) or set(ids) != set(predictions):
        raise ValueError("Caption rows must cover exactly the unique TEST images")
    if dataset == "nsd":
        subset = brainhub_image_ids(rows, reference_source)
        if len(subset) != 982:
            raise ValueError("Expected 982 BrainHub images")
        references = {image_id: reference_source[str(i)] for i, image_id in enumerate(subset)}
    else:
        references, _ = align_raw_references(rows, reference_source)
    selected_ids = sorted(references)
    gts = tokenize({i: references[i] for i in selected_ids})
    candidates = tokenize({i: [predictions[i]] for i in selected_ids})
    score, _ = Cider().compute_score(gts, candidates)
    return float(100 * score)
