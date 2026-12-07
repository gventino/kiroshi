# The whole CI, run locally (there is no hosted CI): `just check` before every commit.

versions := "3.13 3.14"  # besides the project's own environment (3.15)

check: lint types complexity test matrix smoke docs

lint:
    uv run ruff format --check
    uv run ruff check

types:
    uv run pyright

complexity:
    uv run xenon --max-absolute A --max-modules A --max-average A src

test:
    uv run --all-extras pytest

# The test suite on the older supported Pythons, each in its own environment (.venv-3.13, ...).
matrix:
    #!/usr/bin/env bash
    set -euo pipefail
    for version in {{versions}}; do
        echo "== Python $version"
        UV_PROJECT_ENVIRONMENT=.venv-$version uv run -q --python $version --all-extras pytest -q -p no:cacheprovider
    done

# The demos that make their own data, end to end, into a throwaway folder.
smoke:
    #!/usr/bin/env bash
    set -euo pipefail
    output=$(mktemp -d)
    trap 'rm -rf "$output"' EXIT
    uv run --all-extras python demo/classic_vision.py --output "$output/vision" > /dev/null
    uv run --all-extras python demo/video_tracking.py --output "$output/video" > /dev/null
    echo "demos ok"

# API reference in site/ (open site/index.html).
docs:
    uv run --all-extras pdoc kiroshi -o site --no-search > /dev/null
    @echo "docs in site/"

fmt:
    uv run ruff format
    uv run ruff check --fix
