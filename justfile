# The whole CI, run locally (there is no hosted CI): `just check` before every commit.

versions := "3.13 3.14"  # besides the project's own environment (3.15)
extras := "seaborn,stats,skimage,yaml,anim"

check: lint types complexity test matrix lowest smoke package docs

lint:
    uv run ruff format --check
    uv run ruff check

types:
    uv run pyright

complexity:
    uv run xenon --max-absolute A --max-modules A --max-average A src

test:
    uv run --all-extras pytest

# The GPU tests on Python 3.14 with CuPy (needs an NVIDIA GPU, so not part of check).
test-gpu:
    UV_PROJECT_ENVIRONMENT=.venv-gpu uv run -q --python 3.14 --all-extras --group gpu pytest -q -p no:cacheprovider -m gpu

# The CPU and GPU benchmark behind DESIGN.md section 10 (needs an NVIDIA GPU): `just bench --sizes 1mp`.
bench *args:
    UV_PROJECT_ENVIRONMENT=.venv-gpu uv run -q --python 3.14 --all-extras --group gpu python bench/gpu.py {{args}}

# The test suite on the older supported Pythons, each in its own environment (.venv-3.13, ...).
matrix:
    #!/usr/bin/env bash
    set -euo pipefail
    for version in {{versions}}; do
        echo "== Python $version"
        UV_PROJECT_ENVIRONMENT=.venv-$version uv run -q --python $version --all-extras pytest -q -p no:cacheprovider
    done

# The test suite on Python 3.13 with the oldest dependency versions pyproject.toml allows (.venv-lowest).
lowest:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "== lowest dependency versions"
    uv venv -q --clear --python 3.13 .venv-lowest
    VIRTUAL_ENV=.venv-lowest uv pip install -q --resolution lowest-direct -e ".[{{extras}}]"
    VIRTUAL_ENV=.venv-lowest uv pip install -q "pytest>=9" "hypothesis>=6"
    .venv-lowest/bin/python -m pytest -q -p no:cacheprovider -W ignore::DeprecationWarning

# The demos that make their own data, end to end, into a throwaway folder.
smoke:
    #!/usr/bin/env bash
    set -euo pipefail
    output=$(mktemp -d)
    trap 'rm -rf "$output"' EXIT
    uv run --all-extras python demo/classic_vision.py --output "$output/vision" > /dev/null
    uv run --all-extras python demo/video_tracking.py --output "$output/video" > /dev/null
    echo "demos ok"

# The wheel and sdist as PyPI will see them: valid metadata, and a wheel that works in a clean environment.
package:
    #!/usr/bin/env bash
    set -euo pipefail
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    uv build -q -o "$work/dist"
    uvx -q twine check --strict "$work"/dist/*
    uv venv -q --python 3.13 "$work/venv"
    wheel=$(ls "$work"/dist/*.whl)
    VIRTUAL_ENV="$work/venv" uv pip install -q "kiroshi-optics[{{extras}}] @ file://$wheel"
    (cd "$work" && venv/bin/python -I -c 'import kiroshi, pathlib; root = pathlib.Path(kiroshi.__file__).parent; assert "site-packages" in str(root) and (root / "py.typed").exists(), root; print("wheel", kiroshi.__version__, "ok")')
    "$work/venv/bin/python" demo/classic_vision.py --output "$work/vision" > /dev/null

# The documentation site in site/ (Zensical; strict: broken links and missing snippets fail).
docs:
    uv run -q --group docs zensical build --clean --strict
    @echo "docs in site/"

# The documentation with live reload, on http://localhost:8000.
docs-serve:
    uv run --group docs zensical serve --open

# The documentation's figures and diagrams (docs/assets), made from a synthetic lesion.
docs-figures:
    uv run --all-extras python scripts/docs_figures.py

# Publish site/ to the gh-pages branch, which GitHub Pages serves (Settings > Pages > Deploy from a branch).
docs-deploy: docs
    #!/usr/bin/env bash
    set -euo pipefail
    test -z "$(git status --porcelain)" || { echo "the working tree is not clean"; exit 1; }
    remote=$(git remote get-url origin)
    revision=$(git rev-parse --short HEAD)
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    cp -r site/. "$work"
    touch "$work/.nojekyll"
    git -C "$work" init -q -b gh-pages
    git -C "$work" add -A
    git -C "$work" commit -qm "docs: build of $revision"
    git -C "$work" push -qf "$remote" gh-pages
    echo "published the docs of $revision to gh-pages"

fmt:
    uv run ruff format
    uv run ruff check --fix

# Publish a version to TestPyPI, then to PyPI on a yes: `just release 0.1.0` (needs the steps in RELEASING.md).
release version:
    #!/usr/bin/env bash
    set -euo pipefail
    test -z "$(git status --porcelain)" || { echo "the working tree is not clean"; exit 1; }
    grep -q '^## \[{{version}}\]' CHANGELOG.md || { echo "CHANGELOG.md has no [{{version}}] section"; exit 1; }
    # tokens from the environment, else from the keyring (scripts/store-pypi-tokens.sh)
    TESTPYPI_TOKEN=${TESTPYPI_TOKEN:-$(secret-tool lookup service kiroshi-optics index testpypi || true)}
    PYPI_TOKEN=${PYPI_TOKEN:-$(secret-tool lookup service kiroshi-optics index pypi || true)}
    [ -n "$TESTPYPI_TOKEN" ] && [ -n "$PYPI_TOKEN" ] || { echo "no tokens: run scripts/store-pypi-tokens.sh"; exit 1; }
    uv version -q {{version}}
    just check
    rm -rf dist
    uv build -q
    uv publish --index testpypi --token "$TESTPYPI_TOKEN"
    just from-testpypi {{version}}
    read -rp "Publish kiroshi-optics {{version}} to PyPI? [y/N] " answer
    if [ "$answer" != y ]; then git checkout -- pyproject.toml uv.lock; exit 1; fi
    uv publish --token "$PYPI_TOKEN"
    git commit -qam "release: {{version}}"
    git tag -a v{{version}} -m "kiroshi {{version}}"
    git push origin HEAD v{{version}}
    gh release create v{{version}} --title "kiroshi {{version}}" --notes "$(just notes {{version}})"
    echo "published {{version}}: https://pypi.org/project/kiroshi-optics/{{version}}/"

# A version's section of CHANGELOG.md, without its heading (the GitHub release notes).
notes version:
    @awk '/^## \[{{version}}\]/ { on = 1; next } /^## \[|^\[/ { on = 0 } on' CHANGELOG.md | sed -e '/./,$!d'

# Install a version from TestPyPI (dependencies from PyPI) into a throwaway project and run a demo with it.
from-testpypi version:
    #!/usr/bin/env bash
    set -euo pipefail
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    printf '%s\n' '[project]' 'name = "release-check"' 'version = "0"' 'requires-python = ">=3.13"' \
        'dependencies = ["kiroshi-optics[{{extras}}]=={{version}}"]' \
        '[tool.uv]' 'package = false' \
        '[[tool.uv.index]]' 'name = "testpypi"' 'url = "https://test.pypi.org/simple/"' 'explicit = true' \
        '[tool.uv.sources]' 'kiroshi-optics = { index = "testpypi" }' > "$work/pyproject.toml"
    for attempt in 1 2 3 4 5; do  # TestPyPI takes a moment to list a new upload
        uv sync -q --refresh --project "$work" --python 3.13 && break
        [ "$attempt" = 5 ] && exit 1
        echo "not on TestPyPI yet, retrying"; sleep 30
    done
    uv run -q --project "$work" --no-sync python demo/classic_vision.py --output "$work/vision" > /dev/null
    echo "TestPyPI {{version}} ok"
