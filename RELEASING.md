# Releasing

Releases are published from a maintainer's machine with `just release`; there is no hosted CI.

## Once

1. Create accounts on [PyPI](https://pypi.org) and [TestPyPI](https://test.pypi.org), with two-factor
   authentication.
2. Create an API token on each. The first upload needs an account-wide token; after it, replace it with a
   token scoped to `kiroshi-optics`.
3. Store them in the system keyring, typed without echo:

   ```bash
   scripts/store-pypi-tokens.sh
   ```

   `just release` looks them up there (`secret-tool`, service `kiroshi-optics`). Without a libsecret keyring,
   export `TESTPYPI_TOKEN` and `PYPI_TOKEN` for the release instead; the environment takes precedence.

## Each release

1. Move the entries under `## [Unreleased]` in `CHANGELOG.md` to a new `## [X.Y.Z] - YYYY-MM-DD` section,
   update the links at the bottom, and commit.
2. Run `just release X.Y.Z`. It:
   - stops unless the tree is clean and the changelog has the section;
   - sets the version (`uv version`) and runs `just check`, which includes the lowest dependency versions
     and the built wheel in a clean environment;
   - builds, uploads to TestPyPI, installs from there into a throwaway project and runs a demo;
   - asks before uploading to PyPI, then commits the version, tags `vX.Y.Z` and pushes both.
3. Create the GitHub release from the tag with the changelog section as notes:
   `gh release create vX.Y.Z --notes-file <(sed -n '/^## \[X.Y.Z\]/,/^## \[/p' CHANGELOG.md | sed '1d;$d')`.

Versions follow [Semantic Versioning](https://semver.org); before 1.0, a minor version may change the public
API and the changelog says how. A broken release is yanked on PyPI (never deleted) and fixed with a new patch
version.
