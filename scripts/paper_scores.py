"""Summarize Noema's five-task participant scores or recompute them from checkpoint outputs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = {"vif": ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"],
            "nsd": ["subj01", "subj02", "subj05", "subj07"]}
DATASET_LABELS = {"vif": "ViF (LAION-fMRI)", "nsd": "NSD"}
SPLIT = {"vif": "unique_train_shared_test", "nsd": "nsd_shared1000"}
TEST_SIZE = {"vif": 1121, "nsd": 1000}
TEST_IDS_HASH = {
    "vif": "712dc4e7d7b8cc665626c18d630730d2089a7987e69b3e8ad7dc32b10995a167",
    "nsd": "5c4a77f50a40ca06b734b7c3420b585c49faf46df8e7e196c59399d534aa9bda",
}
REFERENCE_HASH = {
    "vif": {"5fda4794844380c2f52523594a3e8985a596ee9cfef7652b6da2cdfc41c5c204",
            "1728e2ee14740a5527bb1bf54aeab69e5174d7e2645fa48094ada092ff59f564"},
    "nsd": {"5c08d57f054a42cbe5a6dfe758a6d4b16626d235db5a2472c8d29c8fdcd165d9"},
}
CHECKPOINTS = {"vif": (300, "ema", 441000), "nsd": (590, "raw", 993560)}
COLUMNS = {
    "enc_image": ("enc_image_raw", "enc_image_nc"),
    "dec_image": ("dec_image_top1_pct",),
    "dec_caption": ("dec_caption_cider_x100",),
    "xreg": ("xreg_raw", "xreg_nc"),
    "xreg_image": ("xreg_image_raw", "xreg_image_nc"),
}
LABELS = ("Image → brain", "Brain → image (Top-1 %)", "Brain → caption (CIDEr-D ×100)",
          "Region → brain", "Region + image → brain")


def reference_rows(dataset):
    with (ROOT / "reference/participants.csv").open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["dataset"] == dataset]


def participant_statistics(rows, column):
    values = [float(row[column]) for row in rows]
    if not all(map(math.isfinite, values)):
        raise ValueError(f"Nonfinite {column} score")
    return statistics.mean(values), statistics.stdev(values)


def print_table(dataset, rows, epoch, weights, updates=None):
    if sorted(row["subject"] for row in rows) != sorted(SUBJECTS[dataset]):
        raise ValueError(f"Incomplete participant coverage for {dataset}")
    name = DATASET_LABELS[dataset]
    print(f"\n{name}" + (f" · {updates:,} optimizer updates" if updates else ""))
    print(f"Exploratory, development-exposed TEST · {', '.join(SUBJECTS[dataset])}\n")
    print("| Task | Participant mean ± sample SD | NC-normalized mean ± sample SD |")
    print("| --- | ---: | ---: |")
    for label, columns in zip(LABELS, COLUMNS.values(), strict=True):
        scores = []
        for column in columns:
            mean, sd = participant_statistics(rows, column)
            places = 3 if len(columns) == 2 else 1
            scores.append(f"{mean:.{places}f} ± {sd:.{places}f}")
        print(f"| {label} | {scores[0]} | {scores[1] if len(scores) == 2 else '—'} |")


def paper_checkpoint(dataset, checkpoint, tables23=False):
    key = "nsd" if dataset == "nsd" else "laion-fmri"
    record = json.loads((ROOT / "checkpoints.json").read_text())[key]
    if tables23:
        record = record["tables23"]
    if (checkpoint["epoch"], checkpoint["weights"]) != (record["epoch"], record["weights"]):
        raise ValueError(f"Checkpoint differs from release {record['release_id']}; see checkpoints.json")
    # The two LAION runs both use epoch-300 EMA. Older Table 1 score files predate
    # the digest field. The ablation comparison always requires a positive identification.
    if (tables23 or "sha256" in checkpoint) and checkpoint.get("sha256") != record["source_sha256"]:
        raise ValueError(f"Checkpoint SHA-256 differs from release {record['release_id']}")
    return record


def compare_table(scores, published, tables23):
    dataset = scores["dataset"]
    if dataset not in SUBJECTS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    rows = scores["participants"]
    if (sorted(row["subject"] for row in rows) != sorted(SUBJECTS[dataset])
            or any(row["dataset"] != dataset for row in rows)):
        raise ValueError(f"Expected exactly the {dataset} participant set")
    checkpoint = scores["checkpoint"]
    record = paper_checkpoint(dataset, checkpoint, tables23)
    table = "Tables 2 and 3" if tables23 else "Table 1"
    print(f"\nNoema {table} · {DATASET_LABELS[dataset]} · {record['release_id']} · "
          f"{len(rows)} participants\n")
    print("| Task | Paper mean | Run mean | Mean match | Paper SD | Run SD | SD match |")
    print("| --- | ---: | ---: | --- | ---: | ---: | --- |")
    matched = 0
    for task, columns in COLUMNS.items():
        # The paper prints raw signed R² for brain tasks. The other tasks have one metric.
        stats = participant_statistics(rows, columns[0])
        cells = [task]
        for value, expected in zip(stats, published[dataset][task], strict=True):
            places = len(expected.partition(".")[2])
            actual = f"{value:.{places}f}"
            if expected.startswith("."):
                actual = actual.removeprefix("0")
            matches = actual == expected
            matched += matches
            cells.extend((expected, actual, "yes" if matches else "NO"))
        print("| " + " | ".join(cells) + " |")
    return matched


def score_retrieval(path, image_ids, *, full_gallery=False):
    import numpy as np

    with np.load(path, allow_pickle=False) as artifact:
        similarity = artifact["similarity"]
        if (artifact["image_ids"].tolist() != image_ids or str(artifact["gallery"]) != "raw_dinov3_flat"
                or str(artifact["query"]) != "fmri_decoded"):
            raise ValueError(f"{path}: wrong image order, queries or gallery")
    n = len(image_ids)
    if similarity.shape != (n, n) or not n or not np.isfinite(similarity).all():
        raise ValueError(f"{path}: expected a finite square similarity matrix")

    def top1(block):
        correct = np.diag(block)[:, None]
        wins = (block > correct).sum(axis=1) == 0
        tied = (block == correct).sum(axis=1)
        return np.mean(wins / tied)

    if full_gallery:
        return float(100 * top1(similarity))
    if n < 300:
        raise ValueError(f"{path}: expected at least 300 images for the 300-way protocol")
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(30):
        chosen = rng.choice(n, size=300, replace=False)
        draws.append(top1(similarity[np.ix_(chosen, chosen)]))
    return float(100 * np.mean(draws))


def brain_values(task, entry):
    metrics = entry["metrics"]
    if task == "enc_image":
        return metrics["mean_r2"], metrics["mean_r2_normalized"]
    if entry["region_protocol"] != "single_roi_to_all_others":
        raise ValueError("Region scoring requires one source ROI and its complement")
    raw = statistics.mean(v["fmri_held_mean_r2"] for v in metrics["by_source_roi"].values())
    return raw, metrics["mean_nc_signed_r2"]


def score_participants(report, dataset, evaluation, references, *, n_images, image_ids_sha256,
                       full_gallery=False):
    """Score each participant on a fixed gallery using that block's human references."""
    from paper_support.captions import read_references, score_caption_rows

    if hashlib.sha256(references.read_bytes()).hexdigest() not in REFERENCE_HASH[dataset]:
        raise ValueError("Caption reference file differs from the paper version; see docs/evaluation.md")
    refs = read_references(dataset, references)
    rows = []
    for subject in SUBJECTS[dataset]:
        entries = report["per_subject"][subject]
        ids = entries["enc_image"]["image_ids"]
        digest = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
        if len(ids) != n_images or digest != image_ids_sha256:
            raise ValueError(f"{subject}: image IDs or their order differ from the paper gallery")
        artifacts = evaluation / subject
        row = {"dataset": dataset, "subject": subject}
        for task, columns in COLUMNS.items():
            entry = entries[task]
            if ids != entry["image_ids"] or entry["checkpoint"] != report["checkpoint"]:
                raise ValueError(f"{subject} {task}: checkpoint or ordered image IDs differ")
            if task == "dec_image":
                values = [score_retrieval(artifacts / "dec_image_similarity.npz", ids, full_gallery=full_gallery)]
            elif task == "dec_caption":
                predictions = json.loads((artifacts / "caption_predictions.json").read_text())
                values = [score_caption_rows(dataset, predictions, ids, refs)]
            else:
                values = brain_values(task, entry)
            row.update(zip(columns, values, strict=True))
        rows.append(row)

    return rows


def score(args):
    dataset = args.dataset
    report = json.loads((args.evaluation / "five_task_summary.json").read_text())
    subjects = SUBJECTS[dataset]
    protocol = report["protocol"]
    if (not report["complete"] or set(report["per_subject"]) != set(subjects)
            or protocol["split"] != SPLIT[dataset] or protocol["evaluation_split"] != "test"
            or protocol["val_frac"] != 0 or protocol["averaging"] != "input_per_image"
            or not protocol["exploratory"] or protocol["config"]["training"]["average_repeats"] is not False):
        raise ValueError("Expected all participants, five tasks, single-trial TRAIN and repeat-averaged exploratory TEST")
    checkpoint = report["checkpoint"]
    epoch, weights = checkpoint["epoch"], checkpoint["weights"]
    if args.check_reference:
        paper_checkpoint(dataset, checkpoint)
    rows = score_participants(report, dataset, args.evaluation, args.references,
                              n_images=TEST_SIZE[dataset], image_ids_sha256=TEST_IDS_HASH[dataset])
    print_table(dataset, rows, epoch, weights)
    if args.check_reference:
        reference = {r["subject"]: r for r in reference_rows(dataset)}
        for row in rows:
            for columns in COLUMNS.values():
                for column in columns:
                    expected = float(reference[row["subject"]][column])
                    if not math.isclose(expected, row[column], rel_tol=0, abs_tol=1e-5):
                        raise ValueError(f"{row['subject']} {column}: got {row[column]}, expected {expected}")
        print("All participant scores agree with the stored results within 1e-5.")
    if args.output:
        identity = {key: checkpoint[key] for key in ("epoch", "weights", "sha256") if key in checkpoint}
        with args.output.open("x") as stream:
            json.dump({"dataset": dataset, "checkpoint": identity,
                       "participants": rows}, stream, indent=2, allow_nan=False)
            stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("reference", help="Aggregate the stored Noema participant scores")
    score_parser = commands.add_parser("score", help="Recompute paper metrics from a five-task evaluation")
    for name, description in (("compare-table1", "Compare the main checkpoint scores with Table 1"),
                              ("compare-tables23", "Compare the full-model control scores with Tables 2 and 3")):
        compare = commands.add_parser(name, help=description)
        compare.add_argument("scores", type=Path, nargs="+", help="One or more JSON files created by score --output")
    for command in (replay, score_parser):
        command.add_argument("--dataset", choices=("vif", "nsd", "laion"), required=command is score_parser,
                             help="ViF (also named laion in the dataset code) or NSD")
    score_parser.add_argument("--evaluation", type=Path, required=True, help="Directory containing five_task_summary.json")
    score_parser.add_argument("--references", type=Path, required=True, help="ViF human captions CSV or BrainHub NSD JSON")
    score_parser.add_argument("--check-reference", action="store_true", help="Compare every score against the selected run")
    score_parser.add_argument("--output", type=Path, help="New JSON file for full-precision participant scores")
    args = parser.parse_args()
    if args.command in ("compare-table1", "compare-tables23"):
        tables23 = args.command == "compare-tables23"
        name = "tables23_noema.json" if tables23 else "table1_noema.json"
        published = json.loads((ROOT / "reference" / name).read_text())["datasets"]
        matched = 0
        seen = set()
        for path in args.scores:
            try:
                document = json.loads(path.read_text())
                dataset = document["dataset"]
                if dataset in seen:
                    raise ValueError(f"Provide one score file per dataset. {dataset} appears twice.")
                matched += compare_table(document, published, tables23)
                seen.add(dataset)
            except (OSError, KeyError, ValueError, TypeError) as error:
                parser.error(f"{path}: {error}")
        total = 2 * len(COLUMNS) * len(args.scores)
        table = "the shared Noema row of Tables 2 and 3" if tables23 else "Table 1"
        print(f"\n{matched}/{total} means and sample SDs match {table} at the printed precision.")
        if matched != total:
            raise SystemExit(1)
        return
    if args.dataset == "laion":
        args.dataset = "vif"
    if args.command == "reference":
        for dataset in ([args.dataset] if args.dataset else SUBJECTS):
            print_table(dataset, reference_rows(dataset), *CHECKPOINTS[dataset])
    else:
        score(args)


if __name__ == "__main__":
    main()
