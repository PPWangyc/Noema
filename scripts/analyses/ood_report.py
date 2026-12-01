"""Print Noema's paired OOD estimates and optionally plot the raw signed R² panel."""

from math import isclose, isfinite
from statistics import mean


def show_results(pooled, categories, plot_path=None):
    print("ViF OOD · Noema epoch 300 EMA · five participants · 2,000 paired image bootstraps")
    print("\n| Condition or category | Images | Raw signed R² [95% CI] | NC-normalized signed R² [95% CI] |")
    print("| --- | ---: | ---: | ---: |")

    def print_row(label, n, metrics, name):
        cells = []
        for unit in ("raw", "nc"):
            score = metrics[unit][name]
            lo, hi = score["ci95"]
            cells.append(f"{score['point']:.4f} [{lo:.4f}, {hi:.4f}]")
        print(f"| {label} | {n} | {cells[0]} | {cells[1]} |")

    labels = {"image_only": "Image only", "region_only": "V1 only", "region_image": "Image + V1",
              "gain": "Gain from adding the image to V1"}
    total = sum(r["n_images"] for r in categories)
    for key, label in labels.items():
        print_row(label, total, pooled, key)
    for row in categories:
        print_row(f"{row['display_name']} gain", row["n_images"], row["metrics"], "gain")
    if plot_path:
        from io import BytesIO
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
        for i, row in enumerate(categories):
            estimate = row["metrics"]["raw"]["gain"]
            left.plot(estimate["ci95"], [i, i], color="#246385")
            left.scatter(estimate["point"], i, color="#246385")
        left.set(yticks=range(len(categories)), yticklabels=[f"{r['display_name']} ({r['n_images']})" for r in categories],
                 xlabel="Gain in raw signed R²", title="Adding the image to V1")
        left.invert_yaxis()
        left.axvline(0, color=".55", linestyle=":", linewidth=1)
        conditions = ["image_only", "region_only", "region_image"]
        for i, condition in enumerate(conditions):
            estimate = pooled["raw"][condition]
            right.plot([i, i], estimate["ci95"], color="#246385")
            right.scatter(i, estimate["point"], color="#246385")
        right.set(xticks=range(3), xticklabels=[labels[name] for name in conditions],
                  ylabel="Raw signed R²", title=f"All {total} OOD images")
        with BytesIO() as buffer:
            fig.savefig(buffer, format=plot_path.suffix.lstrip("."))
            plot_path.parent.mkdir(exist_ok=True, parents=True)
            with plot_path.open("xb") as stream:
                stream.write(buffer.getbuffer())
        plt.close(fig)


def validate_reference(categories, subjects):
    for row in categories:
        participants = row["participants"]
        if set(participants) != set(subjects):
            raise ValueError(f"{row['key']}: incomplete participant coverage")
        for unit, conditions in row["metrics"].items():
            for name, estimate in conditions.items():
                expected = mean(p[unit][name] for p in participants.values())
                if not isclose(expected, estimate["point"], rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"{row['key']}: participant scores disagree for {unit}/{name}")


def compare_report(report, paper, subjects, checkpoint, tolerance=1e-8):
    """Check published group points and CI endpoints, plus individual category points."""
    if (report["model"] != "Noema" or report["checkpoint_sha256"] != checkpoint
            or report["bootstrap_draws"] != 2000):
        raise ValueError("Expected the paper's Noema checkpoint and 2,000 paired draws")
    expected = {"all": {"n_images": 371, "metrics": paper["pooled"]}}
    expected.update({category["key"]: category for category in paper["categories"]})
    if set(report["scopes"]) != set(expected):
        raise ValueError("Expected the pooled OOD scope and all nine categories")

    errors = {}
    for scope, reference in expected.items():
        result = report["scopes"][scope]
        if result["n_images"] != reference["n_images"] or set(result["participants"]) != set(subjects):
            raise ValueError(f"{scope}: unexpected image count or participants")
        for unit, metrics in reference["metrics"].items():
            for condition, original in metrics.items():
                key = f"{scope}/{unit}/{condition}"
                measured = result["metrics"][unit][condition]
                errors[f"{key}/point"] = abs(measured["point"] - original["point"])
                for idx, (a, b) in enumerate(zip(measured["ci95"], original["ci95"], strict=True)):
                    errors[f"{key}/ci95[{idx}]"] = abs(a - b)
                for subject, row in reference.get("participants", {}).items():
                    actual = result["participants"][subject][unit][condition]["point"]
                    errors[f"{key}/{subject}"] = abs(actual - row[unit][condition])
    for name, difference in errors.items():
        if not isfinite(difference) or difference > tolerance:
            raise ValueError(f"{name}: absolute difference {difference:.6g} exceeds {tolerance:g}")
    print(f"{len(errors)}/{len(errors)} OOD comparisons match. "
          f"Largest absolute difference {max(errors.values()):.3g} (tolerance {tolerance:g}).")
