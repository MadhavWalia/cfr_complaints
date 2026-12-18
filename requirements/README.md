# Locked packages for the pull request checks

`ci.txt` names the exact version and hash of every package `.github/workflows/checks.yml` installs, so a
release elsewhere can't change or break the checks. `pyproject.toml` still says what the code accepts.

Make it again after changing the dependencies in `pyproject.toml`, or to take newer versions:

```bash
uv pip compile pyproject.toml --extra console --extra lightrag --extra optimize --group dev \
  --python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes --no-annotate \
  --custom-compile-command "see requirements/README.md" -o requirements/ci.txt
```

It keeps the versions already there. Add `--upgrade`, or `-P <package>` for one, to move them, then run the
full tests, the database ones too.
