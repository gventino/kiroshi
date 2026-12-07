from pathlib import Path

import numpy as np
import pytest

import kiroshi as ko
from kiroshi import ops
from kiroshi.experiments import stats
from shapes import disk


def segmentation() -> ko.Machine:
    refine = ko.Pipeline.linear(
        [
            ko.apply(ops.morph.opening, size=3).on("mask").with_flag("open"),
            ko.apply(ops.regions.fill_holes).on("mask").with_flag("fill"),
        ],
        name="refine",
    )
    return ko.Pipeline.linear(
        [
            ko.apply(ops.color.to_gray).on("image", into="extras.gray"),
            ko.apply(ops.filters.gaussian, sigma=1.0).on("extras.gray").named("smooth").with_flag("smooth"),
            ko.apply(ops.threshold.otsu, above=False).on("extras.gray", into="mask"),
            refine,
        ],
        name="segment",
    )


def lesion(seed: int) -> ko.Sample:
    """Dark disk with a hole and salt noise on a light background; the reference is the full disk."""
    rng = np.random.default_rng(seed)
    radius = int(rng.integers(10, 20))
    reference = disk(64, radius)
    image = np.full((64, 64, 3), 200, np.uint8)
    image[reference] = 60
    image[disk(64, 3)] = 200  # hole in the middle
    image[rng.random((64, 64)) < 0.02] = 60  # dark specks outside
    return ko.Sample(id=f"s{seed}", frame=ko.Frame(image=image, reference=reference))


def dataset() -> list[ko.Sample]:
    return [lesion(seed) for seed in range(8)]


def test_configure_reaches_nested_steps() -> None:
    pipeline = ko.configure(segmentation(), "refine.opening", size=7)
    assert pipeline.nodes["refine"].nodes["opening"].kwargs == {"size": 7}  # type: ignore[attr-defined]
    assert segmentation().nodes["refine"].nodes["opening"].kwargs == {"size": 3}  # type: ignore[attr-defined]
    both = ko.configure_all(segmentation(), {"smooth": {"sigma": 2.0}, "refine.opening": {"size": 5}})
    assert both.nodes["smooth"].kwargs["sigma"] == 2.0  # type: ignore[attr-defined]


def test_configure_errors() -> None:
    with pytest.raises(KeyError, match="children"):
        ko.configure(segmentation(), "refine.nope", size=1)
    with pytest.raises(TypeError, match="size"):
        ko.configure(segmentation(), "refine.opening", sizee=1)
    with pytest.raises(TypeError, match="no parameters"):
        ko.configure(segmentation(), "refine", size=1)


def test_ablation_variants() -> None:
    variants = ko.experiments.ablation(segmentation())
    assert len(variants) == 8 and variants[0].label == "full" and variants[-1].label == "none"
    assert {variant.label for variant in variants} >= {"without open", "only smooth"}
    assert variants[-1].flags.enabled == {"fill": False, "open": False, "smooth": False}
    assert [v.label for v in ko.experiments.ablation(segmentation(), ["open"])] == ["full", "none of open"]


def test_grid_sensitivity_and_product() -> None:
    space = {"smooth": {"sigma": [1.0, 2.0]}, "refine.opening": {"size": [3, 5, 7]}}
    grid = ko.experiments.grid(space)
    assert len(grid) == 6 and grid[0].label == "smooth.sigma=1.0; refine.opening.size=3"
    assert grid[0].columns() == {"smooth.sigma": 1.0, "refine.opening.size": 3}
    assert len(ko.experiments.sensitivity(space)) == 5
    combined = ko.experiments.product(ko.experiments.ablation(segmentation(), ["open"]), grid[:2])
    assert len(combined) == 4 and combined[0].label.startswith("full + ")
    assert combined[0].columns()["flag:open"] is True


def test_stats_helpers() -> None:
    low, high = stats.bootstrap_ci(np.arange(100.0))
    assert low < 49.5 < high and high - low < 15
    assert np.isnan(stats.bootstrap_ci([])[0])
    differences = np.array([0.1, 0.2, -0.05, 0.3, 0.15, 0.0, 0.25])
    assert 0 < stats.wilcoxon(differences) < 0.1  # mostly positive differences
    assert stats.wilcoxon(np.zeros(5)) == 1.0
    assert stats.rank_biserial([1.0, 2.0, 3.0]) == 1.0 and stats.rank_biserial([0.0]) == 0.0
    assert stats.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_experiment_scores_every_variant_on_every_sample() -> None:
    variants = [ko.experiments.baseline("full"), *ko.experiments.ablation(segmentation(), ["fill"])[1:]]
    table = ko.Experiment(segmentation(), variants).run(dataset())
    assert len(table.data) == 16 and table.variants == ["full", "none of fill"]
    full, without_fill = table.values("full", "dice"), table.values("none of fill", "dice")
    assert (full > without_fill).all() and full.mean() > 0.97
    comparison = table.compare("full", "none of fill")
    assert comparison["difference"] > 0 and comparison["better"] == 8 and comparison["p"] < 0.05
    summary = table.summary().loc["full"].to_dict()
    assert float(summary["ci_low"]) <= full.mean() <= float(summary["ci_high"])
    assert table.ranking().index[0] == "full"
    assert list(table.against("full").columns)[-1] == "p_holm"


def test_ablation_reuses_shared_prefixes() -> None:
    memory = ko.MemoryCache()
    pipeline = segmentation()
    ko.Experiment(pipeline, ko.experiments.ablation(pipeline)).run(dataset()[:2], cache=memory)
    # 8 variants x 2 samples would run 5 steps each without the cache
    assert memory.misses < 8 * 2 * 5 / 2 and memory.hits > 0


def test_measures_and_missing_reference() -> None:
    samples = [ko.Sample(id="x", frame=lesion(0).frame.model_copy(update={"reference": None}))]
    table = ko.Experiment(
        segmentation(),
        [ko.experiments.baseline()],
        measures=lambda f: {"area": float(f.mask.sum()) if f.mask is not None else 0.0},
    ).run(samples)
    assert "dice" not in table.data.columns and table.data["area"].iloc[0] > 0


def test_results_save_and_load(tmp_path: Path) -> None:
    table = ko.Experiment(segmentation(), [ko.experiments.baseline()]).run(dataset()[:2])
    folder = table.save(tmp_path / "results")
    loaded = ko.ResultTable.load(folder, table.metrics)
    assert loaded.data.shape == table.data.shape and (folder / "means.csv").exists()


def test_duplicate_labels_and_unknown_variants() -> None:
    with pytest.raises(ValueError, match="unique"):
        ko.Experiment(segmentation(), [ko.experiments.baseline(), ko.experiments.baseline()])
    table = ko.Experiment(segmentation(), [ko.experiments.baseline()]).run(dataset()[:1])
    with pytest.raises(KeyError, match="variants"):
        table.values("nope", "dice")


def test_experiment_gives_the_same_table_with_processes() -> None:
    variants = ko.experiments.ablation(segmentation(), ["fill", "open"])
    serial = ko.Experiment(segmentation(), variants).run(dataset()[:3])
    parallel = ko.Experiment(segmentation(), variants).run(dataset()[:3], executor=ko.exec.Process(workers=2))
    assert serial.data.equals(parallel.data) and serial.variants == [v.label for v in variants]


def test_ablation_of_a_subset_says_which_flags() -> None:
    labels = [v.label for v in ko.experiments.ablation(segmentation(), ["open", "fill"])]
    assert labels == ["full", "without fill", "without open", "none of open, fill"]
    assert ko.experiments.ablation(segmentation())[-1].label == "none"


def test_evaluation_at_the_original_resolution() -> None:
    blank_reference = ko.apply(np.zeros_like).on("reference")  # the output's reference is useless...
    shrink = ko.apply(ops.geometry.resize, size=(32, 32)).on("mask")
    small = ko.Pipeline.linear([segmentation(), shrink, blank_reference], name="small")
    samples = dataset()[:2]
    at_output = ko.Experiment(small, [ko.experiments.baseline()]).run(samples)
    at_input = ko.Experiment(small, [ko.experiments.baseline()], resolution="input").run(samples)
    assert (at_output.values("baseline", "dice") == 0).all()
    assert (at_input.values("baseline", "dice") > 0.8).all()  # ...the input's, at 64 x 64, is the real one
