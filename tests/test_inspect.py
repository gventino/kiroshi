import kiroshi as ko
from steps import branching, channel_extra, increment, threshold_meta


def test_walk_yields_every_node_with_its_path() -> None:
    inner = ko.Pipeline.linear([increment], name="inner")
    paths = [path for path, _ in ko.walk(ko.Pipeline.linear([increment, inner], name="outer"))]
    assert paths == [("outer",), ("outer", "increment"), ("outer", "inner"), ("outer", "inner", "increment")]


def test_mermaid_shows_guards_and_finals() -> None:
    diagram = ko.to_mermaid(branching())
    assert diagram.splitlines()[0] == "stateDiagram-v2"
    assert "s0 --> s1: is_low" in diagram and "s0 --> s2\n" in diagram
    assert "s1 --> [*]" in diagram and "s2 --> [*]" in diagram


def test_mermaid_draws_nested_blocks_only_when_deep() -> None:
    parallel = ko.Parallel({"a": threshold_meta, "b": channel_extra}, name="both")
    pipeline = ko.Pipeline.linear([ko.Pipeline.linear([increment], name="inner"), parallel], name="outer")
    deep, shallow = ko.to_mermaid(pipeline), ko.to_mermaid(pipeline, deep=False)
    assert 'state "inner" as s0 {' in deep and 'state "a"' in deep
    assert "{" not in shallow


def test_mermaid_draws_parallel_branches_as_concurrent_regions() -> None:
    inner = ko.Pipeline.linear([increment, increment], name="inner")
    parallel = ko.Parallel({"a": threshold_meta, "b": inner}, name="both")
    lines = ko.to_mermaid(ko.Pipeline.linear([parallel], name="outer")).splitlines()
    start = lines.index('    state "both" as s0 {')
    block = lines[start : lines.index("    }", start) + 1]
    assert block.count("        --") == 1  # two branches, one separator
    assert any('state "b" as' in line and line.endswith("{") for line in block)  # the sub-pipeline is drawn inside
