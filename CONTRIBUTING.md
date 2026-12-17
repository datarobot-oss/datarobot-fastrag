# Contributing Guidelines

Guidelines for developing and contributing to this project.

## List of project maintainers

- [Alex Shoop](https://github.com/akshoop)
- [Mikael B](https://github.com/frlnx)
- Nickolai Novik

## Development setup

### Python version

The repo pins its development Python version in [`.python-version`](.python-version) (this is ignored by git). The package supports Python `>=3.13` (see `requires-python` in `pyproject.toml`), and CI also runs on 3.13.

[uv](https://docs.astral.sh/uv/) reads `.python-version` automatically, and downloads that Python if you don't already have it:

```bash
git clone https://github.com/datarobot-oss/datarobot-fastrag
cd datarobot-fastrag
uv python pin 3.15
uv sync              # creates .venv with the pinned Python and installs the dev dependencies
```

`uv venv` and `uv run` also pick up `.python-version`, so you don't need to pass `--python`. `make install-deps` runs `uv sync` for you.

To try a different version without editing the file, pass it explicitly, for example `uv sync --python 3.13`. To change your local pin, run `uv python pin <version>`.

If you don't use uv, [pyenv](https://github.com/pyenv/pyenv) also reads `.python-version`. Run `pyenv install` in the repo, then create a virtualenv with that interpreter:

```bash
pyenv install            # installs the version in .python-version
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Pre-commit hooks

The repo uses [pre-commit](https://pre-commit.com/) hooks (see [`.pre-commit-config.yaml`](.pre-commit-config.yaml)) to block secrets (gitleaks, private keys), large files and merge-conflict markers, and to fix trailing whitespace and missing end-of-file newlines before a commit is made. CI runs gitleaks too, but by then the secret is already in your history, so please install the hooks locally:

```bash
uv tool install pre-commit   # or: pipx install pre-commit
pre-commit install           # installs the git hook in this clone
```

After that, the hooks run on the files you stage each time you `git commit`. To run them against the whole repo, for example right after installing them:

```bash
pre-commit run --all-files
```

If a hook changes a file, for example by removing trailing whitespace, the commit stops. Stage the fixed file and commit again.

## Opening new issues

- Before opening a new issue check if there are any existing issues or pull requests that match your case
- Open an issue, and make sure to label the issue accordingly - bug, improvement, feature request, etc...
- Be as specific and detailed as possible

## Did you find a bug?

- Do not open up a GitHub issue if the bug is a security
vulnerability, instead follow the reporting process in [SECURITY.md](SECURITY.md)
- Ensure the bug was not already reported in the project's Issues section
- Open an issue as described above

## Responding to issues and pull requests

This project's maintainers will make every effort to respond to any
open issues as soon as possible.

If you don't get a response within seven days of creating your issue or
pull request, please send us an email at oss-community-management@datarobot.com
