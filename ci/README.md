# CI workflow

`github-actions-ci.yml` is the GitHub Actions workflow (ruff lint, pytest, Docker build and
smoke test). It is kept here because the token that opened this PR could not write to
`.github/workflows/`. To enable it:

```bash
mkdir -p .github/workflows && git mv ci/github-actions-ci.yml .github/workflows/ci.yml
```
