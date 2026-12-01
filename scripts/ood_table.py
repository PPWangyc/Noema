"""Score or compare the two Noema rows of the supplementary LAION-fMRI OOD table."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path

from paper_scores import COLUMNS, ROOT, SUBJECTS, participant_statistics, score_participants


REFERENCE = ROOT / "reference/analyses/ood_table.json"
DATASET = "vif"


def checkpoint_identity():
    archive = json.loads((ROOT / "checkpoints.json").read_text())["laion-fmri"]
    return {"epoch": archive["epoch"], "weights": archive["weights"], "sha256": archive["source_sha256"]}


def score(evaluation, references, specs):
    identity = checkpoint_identity()
    scores = {"dataset": DATASET, "checkpoint": identity, "blocks": {}}
    for split, spec in specs.items():
        directory = evaluation / split
        report = json.loads((directory / "five_task_summary.json").read_text())
        protocol = report["protocol"]
        checkpoint = report["checkpoint"]
        digest = checkpoint.get("sha256")
        if digest is None:
            # Legacy evaluation reports record the exact file path, before digest metadata was added.
            with Path(checkpoint["path"]).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if ((checkpoint["epoch"], checkpoint["weights"]) != (identity["epoch"], identity["weights"])
                or digest != identity["sha256"]):
            raise ValueError(f"{split}: expected the published LAION-fMRI checkpoint")
        if (not report["complete"] or set(report["per_subject"]) != set(SUBJECTS[DATASET])
                or protocol["evaluation_split"] != split or protocol["split"] != "unique_train_shared_test"
                or protocol["averaging"] != "input_per_image" or protocol["val_frac"] != 0
                or protocol["config"]["training"]["average_repeats"] is not False):
            raise ValueError(f"{split}: expected all five tasks on the paper's split and repeat protocol")
        scores["blocks"][split] = score_participants(
            report, DATASET, directory, references, n_images=spec["n_images"],
            image_ids_sha256=spec["image_ids_sha256"], full_gallery=split == "test_4rep")
    return scores


def compare(scores, specs):
    if (scores["dataset"] != DATASET or scores["checkpoint"] != checkpoint_identity()
            or set(scores["blocks"]) != set(specs)):
        raise ValueError("Expected the two LAION-fMRI blocks from the selected epoch 300 EMA checkpoint")
    matched = 0
    for split, spec in specs.items():
        rows = scores["blocks"][split]
        if (sorted(r["subject"] for r in rows) != sorted(SUBJECTS[DATASET])
                or any(r["dataset"] != DATASET for r in rows)):
            raise ValueError(f"{split}: incomplete participant coverage")
        print(f"\n{split} · {spec['n_images']} images · mean ± participant sample SD")
        print("| Task | Paper | Rerun | Mean match | SD match |")
        print("| --- | ---: | ---: | --- | --- |")
        for task, expected in spec["mean_sd"].items():
            mean_sd = participant_statistics(rows, COLUMNS[task][0])
            actual = [str(Decimal(str(value)).quantize(Decimal(cell), rounding=ROUND_HALF_UP))
                      for value, cell in zip(mean_sd, expected, strict=True)]
            flags = ["yes" if a == e else "NO" for a, e in zip(actual, expected, strict=True)]
            matched += flags.count("yes")
            print(f"| {task} | {' ± '.join(expected)} | {' ± '.join(actual)} | {' | '.join(flags)} |")
    print(f"\n{matched}/20 means and sample SDs match the appendix OOD table.")
    return matched == 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    replay = sub.add_parser("score", help="Recompute the two rows from five-task evaluation outputs.")
    replay.add_argument("--evaluation", type=Path, required=True, help="Directory containing ood/ and test_4rep/.")
    replay.add_argument("--references", type=Path, default=Path("data/stimuli/task-images_desc-captions.csv"))
    replay.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("compare", help="Compare an existing score file at the paper's printed precision.")
    check.add_argument("scores", type=Path)
    args = parser.parse_args()
    specs = json.loads(REFERENCE.read_text())["blocks"]
    if args.command == "score":
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        results = score(args.evaluation, args.references, specs)
        with args.output.open("x") as stream:
            json.dump(results, stream, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        results = json.loads(args.scores.read_text())
    if not compare(results, specs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
