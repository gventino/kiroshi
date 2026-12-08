"""Parameter study of the PDI segmentation: sensitivity, grid, product and ablation in one experiment.

Every variant changes parameters by their path in the pipeline (`segment.gaussian`, `refine.closing`,
`refine.central`) or switches flags, without rebuilding anything. Samples run in worker processes, and
inside each sample the steps shared by several variants run once.

    uv run python demo/parameter_study.py --limit 30 --workers 8

Outputs (in --output): every row (`results.csv`), the ranking, the comparison of every variant with the
baseline (Holm-adjusted p-values), the sensitivity curves and the grid's heatmap drawn with seaborn.
"""

import argparse
import os
from itertools import islice
from pathlib import Path
from time import perf_counter

import pandas as pd

import kiroshi as ko
from segment_lesions import pipeline

SENSITIVITY = {
    "segment.gaussian": {"sigma": [2.0, 4.0, 16.0, 32.0]},
    "refine.closing": {"size": [3, 25, 61]},
    "refine.central": {"min_fraction": [0.05, 0.3, 0.5]},
}
BASELINE = {"segment.gaussian.sigma": 8.0, "refine.closing.size": 9, "refine.central.min_fraction": 0.1}
GRID = {"segment.gaussian": {"sigma": [4.0, 8.0, 16.0]}, "refine.closing": {"size": [9, 25, 61]}}


def variants(segmentation: ko.Machine) -> list[ko.Variant]:
    baseline = ko.experiments.baseline()
    sensitivity = ko.experiments.sensitivity(SENSITIVITY)
    grid = ko.experiments.grid(GRID)
    # every combination of two flags, each one with and without a larger closing element
    larger_closing = [
        ko.experiments.baseline("closing=9"),
        *ko.experiments.sensitivity({"refine.closing": {"size": [61]}}),
    ]
    combined = ko.experiments.product(ko.experiments.ablation(segmentation, ["remove_hair", "opening"]), larger_closing)
    return [baseline, *sensitivity, *grid, *combined]


def sensitivity_curves(table: ko.ResultTable) -> pd.DataFrame:
    """Long table (parameter, value, dice) of the one-at-a-time variants, plus the baseline value of each."""
    means = table.means()["dice"]
    rows = [
        {"parameter": f"{path}.{name}", "value": value, "dice": means[f"{path}.{name}={value}"]}
        for path, parameters in SENSITIVITY.items()
        for name, values in parameters.items()
        for value in values
    ]
    rows += [
        {"parameter": parameter, "value": value, "dice": means["baseline"]} for parameter, value in BASELINE.items()
    ]
    return pd.DataFrame(rows).sort_values(["parameter", "value"])


def grid_table(table: ko.ResultTable) -> pd.DataFrame:
    means = table.means()["dice"]
    sigma, size = GRID["segment.gaussian"]["sigma"], GRID["refine.closing"]["size"]
    rows = [
        {"sigma": s, "closing": c, "dice": means[f"segment.gaussian.sigma={s}; refine.closing.size={c}"]}
        for s in sigma
        for c in size
    ]
    return pd.DataFrame(rows)


def figures(table: ko.ResultTable, output: Path) -> None:
    with ko.viz.using("seaborn"):  # the same figure calls, drawn by seaborn
        curves = sensitivity_curves(table)
        for parameter, data in curves.groupby("parameter"):
            figure = ko.viz.lines(data, "value", "dice", title=f"sensitivity of {parameter}")
            ko.viz.save(figure, output / f"sensitivity_{parameter}.png")
        heatmap = ko.viz.heatmap(grid_table(table), "sigma", "closing", "dice", title="mean Dice over the grid")
        ko.viz.save(heatmap, output / "grid.png")
        per_image = table.data[table.data["variant"].isin(["baseline", "none of remove_hair, opening + closing=9"])]
        ko.viz.save(ko.viz.boxes(per_image, "variant", "dice"), output / "baseline_vs_none.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parameter study of the PDI segmentation with kiroshi.")
    data = Path(os.environ.get("ISIC_DATA", Path(__file__).parents[1] / "data"))  # ISIC 2018 folders (demo/README.md)
    parser.add_argument("--images", type=Path, default=data / "ISIC2018_Task1-2_Validation_Input")
    parser.add_argument("--masks", type=Path, default=data / "ISIC2018_Task1_Validation_GroundTruth")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "study")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    segmentation = pipeline(measures=False)
    study = variants(segmentation)
    samples = list(islice(ko.PairedFolder(args.images, args.masks, suffix="_segmentation.png"), args.limit))

    start = perf_counter()
    executor = ko.exec.Process(workers=args.workers)
    table = ko.Experiment(segmentation, study).run(samples, executor=executor, progress=True)
    print(f"{len(study)} variants x {len(samples)} images in {perf_counter() - start:.1f} s\n")

    table.save(args.output)
    ranking = table.ranking("dice")
    ranking.to_csv(args.output / "ranking.csv")
    print("best 5 variants:\n" + ranking.head(5)[["mean", "ci_low", "ci_high"]].round(4).to_string())
    against = table.against("baseline")
    against.to_csv(args.output / "against_baseline.csv")
    significant = against[against["p_holm"] < 0.05]
    print(f"\n{len(significant)} of {len(against)} variants differ from the baseline (Holm-adjusted p < 0.05):")
    print(significant[["difference", "p_holm", "better", "worse"]].round(4).to_string())
    figures(table, args.output)
    print(f"\noutputs in {args.output}")


if __name__ == "__main__":
    main()
