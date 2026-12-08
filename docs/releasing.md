# Releasing doubler

A release is a GitHub release with a tag `vX.Y.Z` that matches `version` in `pyproject.toml`
(and in `src/doubler/__init__.py` and `CITATION.cff`). Publishing it starts two things:

- **PyPI**: `.github/workflows/release.yml` builds the sdist and wheel, checks that the tag
  matches the version and that the wheel installs and runs, and uploads both with PyPI's
  trusted publishing (no token in the repository).
- **Zenodo**: archives the release and mints a DOI from `.zenodo.json`, if the repository is
  switched on in Zenodo's GitHub settings *before* the release is published.

## One-time setup

**PyPI trusted publisher.** On pypi.org, logged in: Your account → Publishing → "Add a new
pending publisher" (the project does not exist yet; the first upload creates it and reserves
the name), GitHub tab:

| Field | Value |
|---|---|
| PyPI project name | `doubler` |
| Owner | `sandner-art` |
| Repository name | `doubler` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

On GitHub: Settings → Environments → New environment `pypi` (optionally with required
reviewers, so that each upload waits for a click).

**Zenodo.** zenodo.org → log in with GitHub → GitHub (in the account menu) → switch
`sandner-art/doubler` on.

## Each release

1. Set the version in `pyproject.toml`, `src/doubler/__init__.py` and `CITATION.cff`
   (`date-released` too), and head `CHANGELOG.md` with it.
2. Push; wait for CI to pass.
3. GitHub → Releases → Draft a new release → tag `vX.Y.Z` on `main` → notes → Publish.
4. Check the `release` workflow run and https://pypi.org/project/doubler/; Zenodo's DOI appears
   a few minutes later under the concept DOI 10.5281/zenodo.24986750 (all versions,
   in the README and `CITATION.cff`).

A release published before the workflow existed (or a failed upload) is published by hand:
Actions → release → Run workflow → choose the tag. PyPI refuses a version it already has: a
fix needs a new version.
