# Release Checklist (`RELEASE_CHECKLIST.md`)

Follow every gate sequentially before tagging a new release (`vX.Y.Z`):

1. **Version Synchronization:**
   - Verify matching version across `pyproject.toml`, `src/veripattern/_version.py`, `sdk/typescript/package.json`, `benchmarks/manifest.json`, `conda/meta.yaml`, `README.md`, and `CHANGELOG.md`.
2. **Quality & Security Gates:**
   - `ruff check src tests` -> **0 errors**
   - `bandit -r src -q` -> **0 findings**
   - `pytest -v` -> **0 failures** (document explicitly any live external-service tests skipped cleanly when containers are absent)
   - `node --experimental-strip-types --test sdk/typescript/veripattern-client.test.mjs sdk/typescript/upi-client.test.mjs` -> **all passing**
3. **Reproducible Benchmark Verification:**
   - Run `python scripts/run_reproducible_benchmarks.py --seed 42 --output benchmarks/results/latest_seed42.json`.
   - Confirm no metric tables contain unverified or stale claims.
4. **Packaging & Clean Environment Install Verification:**
   - Build artifacts cleanly: `python -m build` and `twine check dist/*`.
   - Install wheel inside a fresh venv: verify `import veripattern`, legacy `import upi` (`DeprecationWarning`), `veripattern --help`, and `upi --help`.
   - Verify `docker build` non-root user + `/health` check when Docker daemon is available.
5. **Release & PyPI Verification:**
   - Merge through a protected `main` branch after all required checks are green. Create a new annotated tag `vX.Y.Z`; never move an existing public tag to a different commit.
   - Publish the GitHub Release from that tag. The publish workflow reruns quality checks, compares the tag, installed metadata and runtime version, and publishes only the distributions that passed the smoke test. Confirm OIDC Trusted Publishing succeeds on PyPI.
   - Require the post-publish smoke job to pass before announcing the release.
     It downloads the pinned version from PyPI, matches the wheel byte-for-byte
     against the tested artifact, installs it in a fresh environment, and runs
     the release-tag action code on clean and contaminated data.
   - Build the standalone Conda recipe from the matching release checkout
     (`conda build conda`); its source is the checkout, not a PyPI tarball.
