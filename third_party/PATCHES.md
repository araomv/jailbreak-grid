# Patches to third-party code

Rule: never edit code under `third_party/` when an adapter in `src/jbl/` can do the job.
Every edit that does happen is logged here: date, submodule, commit it applies to, files, reason,
and why an adapter could not do it.

## Edits

None so far.

## Workarounds that avoid an edit

These are adapter-side or packaging-side fixes for upstream problems. They are listed here so that
nobody "fixes" them upstream by accident and so they can be dropped if upstream changes.

| Date | Submodule | Problem | Workaround |
|---|---|---|---|
| 2026-12-06 | AISafetyLab `3fd1573` | `aisafetylab/` has no `__init__.py`, so `setup.py`'s `find_packages()` finds nothing and the editable install maps no modules. | `jbl._thirdparty.prepare_third_party()` appends `third_party/AISafetyLab` to `sys.path`. |
| 2026-12-06 | AISafetyLab `3fd1573` | Logs full prompts and responses at INFO via loguru. | `prepare_third_party()` calls `loguru.logger.disable("aisafetylab")`. |
| 2026-12-06 | AISafetyLab `3fd1573` | `setup.py` pins `torch==2.5.1` and pulls deepspeed. | `[[tool.uv.dependency-metadata]]` in our `pyproject.toml` replaces its dependency list. |
| 2026-12-06 | PandaGuard `2f83562` | `pyproject.toml` hard-requires API SDKs, fastapi, uvicorn, seaborn. | Same: `[[tool.uv.dependency-metadata]]`. |
