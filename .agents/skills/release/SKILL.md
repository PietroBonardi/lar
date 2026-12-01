---
name: release
description: >-
  End-to-end release runbook for lift-area-ratio (lar): bumps version in
  pyproject.toml via PR, tags vX.Y.Z on main to trigger PyPI publication,
  verifies the Publish to PyPI GitHub Actions workflow, and creates a GitHub
  Release with structured changelog notes. Use when the user asks to cut a
  new release, publish a new version to PyPI, tag a release, or create GitHub
  release notes.
---

# Release Runbook (`lift-area-ratio`)

Follow this procedure whenever cutting a new release of `lar`.

## 1. Determine the Next Version

1. Ensure you are on an up-to-date `main` branch (`git checkout main && git pull --prune`).
2. Check the current version in `pyproject.toml` and the latest Git tag:
   ```bash
   git tag -l --sort=-v:refname | head -n 5
   ```
3. Inspect commits since the last tag to recommend a SemVer bump (`PATCH` for bugfixes only, `MINOR` for new features/API additions/behavior changes, `MAJOR` for breaking changes):
   ```bash
   git log <last-tag>..HEAD --oneline
   ```
4. Confirm the target version `X.Y.Z` with the user if not already specified.

## 2. Bump Version via Pull Request

`main` is protected, so never commit directly to `main`.

1. Create a release branch:
   ```bash
   git checkout -b chore/release-vX.Y.Z
   ```
2. Update `version = "X.Y.Z"` in `pyproject.toml`.
3. Run the test suite locally:
   ```bash
   .venv/bin/pytest -v
   ```
4. Commit, push, and open a PR against `main`:
   ```bash
   git add pyproject.toml
   git commit -m "chore: bump version to X.Y.Z"
   git push -u origin chore/release-vX.Y.Z
   gh pr create --base main --head chore/release-vX.Y.Z \
     --title "chore: release vX.Y.Z" \
     --body "Bump package version to X.Y.Z ahead of tagging vX.Y.Z."
   ```
5. Stop and wait for the user to merge the PR on GitHub.

## 3. Sync `main` and Tag the Release

1. Verify the PR is actually `MERGED` before deleting its branch:
   ```bash
   gh pr view <pr-number> --json state,mergedAt
   ```
2. Switch back to `main`, pull, and clean up the release branch:
   ```bash
   git checkout main && git pull --prune
   git branch -d chore/release-vX.Y.Z
   git push origin --delete chore/release-vX.Y.Z 2>/dev/null || true
   ```
3. Create an annotated tag matching `pyproject.toml` and push it to trigger `.github/workflows/publish.yaml`:
   ```bash
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```

## 4. Verify PyPI Publication

Check the `Publish to PyPI` workflow run triggered by the tag:
```bash
gh run list --workflow "Publish to PyPI" --limit 3 --json databaseId,status,conclusion,headBranch,url
```
Inspect the run until `status == "completed"` and confirm `conclusion == "success"` (covering `Run tests`, `Build`, `Check distribution`, and `Publish to PyPI`):
```bash
gh run view <run-id> --json status,conclusion,jobs
```
If any step fails, report the failing step and logs (`gh run view <run-id> --log-failed`) before creating a GitHub Release.

## 5. Create the GitHub Release

Once PyPI publication succeeds, create the GitHub Release linked to `vX.Y.Z` with grouped, user-facing release notes and a full changelog link:

```bash
gh release create vX.Y.Z \
  --title "vX.Y.Z" \
  --notes "$(cat <<'EOF'
## What's Changed
- <bullet points summarizing user-facing changes, grouped logically>

**Full Changelog**: https://github.com/PietroBonardi/lar/compare/<prev-tag>...vX.Y.Z
EOF
)"
```

*(Alternatively, pass `--generate-notes` to let GitHub auto-generate notes from merged PRs.)*

Report both the PyPI workflow run URL and the GitHub Release URL to the user.
