from pathlib import Path

import numpy as np
import pandas as pd

import kiroshi as ko
from kiroshi import ops
from steps import blank, increment


def pipeline() -> ko.Machine:
    gray = ko.apply(ops.color.to_gray).on("image", into="extras.gray").with_flag("gray")
    return ko.Pipeline.linear([increment, gray, increment], name="p")


def samples() -> list[ko.Sample]:
    return [ko.Sample(id=f"s{i}", frame=blank().with_meta(n=i)) for i in range(3)]


def test_results_table() -> None:
    results = ko.run_batch(pipeline(), samples())
    table = ko.tables.of_results(results)
    assert list(table.index) == ["s0", "s1", "s2"] and list(table["n"]) == [2, 3, 4]
    assert list(ko.tables.of_results(results, meta=["n", "missing"]).columns) == ["n", "missing"]


def test_trace_tables_and_step_times() -> None:
    trace = ko.trace(pipeline(), blank().with_meta(n=0), flags={"gray": False})
    table = ko.tables.of_trace(trace)
    assert list(table["path"]) == ["p", "p / increment", "p / to_gray", "p / increment_2"]
    assert list(table["skipped"]) == [False, False, True, False]
    assert table.set_index("name").loc["increment", "writes"] == "meta.n"
    times = ko.tables.step_times(ko.trace_batch(pipeline(), samples()))
    assert set(times.index) == {"p / increment", "p / to_gray", "p / increment_2"}
    assert (times["calls"] == 3).all() and np.isclose(times["share"].sum(), 1.0)
    assert list(times["total"]) == sorted(times["total"], reverse=True)


def test_dataset_and_flags_tables() -> None:
    gray = ko.Frame(image=np.zeros((5, 7), np.uint8), reference=np.zeros((5, 7), bool))
    table = ko.tables.of_dataset([*samples(), ko.Sample(id="g", frame=gray)])
    assert table.loc["s0", "channels"] == 3 and table.loc["g", "channels"] == 1
    assert table.loc["g", "width"] == 7 and bool(table.loc["g", "reference"]) and table.loc["s1", "meta"] == "n"
    assert ko.tables.of_flags(pipeline()).to_dict("records") == [{"flag": "gray", "path": "p / to_gray"}]


def test_samples_from_a_filtered_table(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = []
    for index in range(3):
        image = ko.io.write(tmp_path / f"{index}.png", np.full((4, 4, 3), index * 50, np.uint8))
        mask = ko.io.write(tmp_path / f"{index}_mask.png", np.full((4, 4), 255 * (index % 2), np.uint8))
        rows.append({"id": f"img{index}", "image": image, "mask": mask, "keep": index != 1})
    table = pd.DataFrame(rows).set_index("id")
    loaded = ko.tables.samples(table[table["keep"]], image="image", reference="mask")
    assert [sample.id for sample in loaded] == ["img0", "img2"]
    assert loaded[1].frame.image[0, 0, 0] == 100 and loaded[0].frame.reference is not None
    assert ko.tables.samples(table, image="image")[0].frame.reference is None
