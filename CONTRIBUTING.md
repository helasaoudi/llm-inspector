# Contributing to LLM Inspector

Thanks for helping out! Bug reports, docs fixes, tests, and features are all welcome.

For bugs and ideas, [open an issue](https://github.com/helasaoudi/llm-inspector/issues). For larger changes, please open one before you start coding so we can agree on the approach.

## 1. Get the code

All pull requests target **`dev`**. `main` is used for releases.

### Option A: fork (anyone)

Fork the repo on GitHub, then:

```bash
git clone https://github.com/<your-username>/llm-inspector.git
cd llm-inspector
git remote add upstream https://github.com/helasaoudi/llm-inspector.git
git fetch upstream
git switch --no-track -c feat/my-change upstream/dev
```

### Option B: branch (collaborators with write access)

```bash
git clone https://github.com/helasaoudi/llm-inspector.git
cd llm-inspector
git switch --no-track -c feat/my-change origin/dev
```

Name branches after the type of change, such as `feat/multi-gpu-inspect`, `fix/vram-sum`, or `docs/install-guide`.

## 2. Set up your environment

You need Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
pre-commit install --hook-type commit-msg
```

The hooks run Ruff and check your commit messages. If you are working on embedded `attach()` metrics, install PyTorch too: `pip install -e ".[dev,torch]"`.

## 3. Make your change

- Keep each pull request focused on one thing.
- Add or update tests in `tests/` when behavior changes.
- Update the README or `docs/` when commands or output change.
- Never guess a value. Report it from a live source, or as `Unavailable` with a reason. Estimates belong in the Optimization Analysis section, labeled as projected.

Run the checks before pushing:

```bash
pytest
ruff check .
mypy src
```

Tests must pass on Python 3.11 and 3.12. Ruff and mypy are informational in CI because of existing issues, but please don't add new ones.

## 4. Commit

We use [Conventional Commits](https://www.conventionalcommits.org/), and CI checks every commit in a pull request:

```text
<type>(optional-scope): <short summary>
```

Allowed types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`, `style`, `build`, `revert`.

Write the summary in the imperative, in lowercase, with no trailing period, and keep the line under about 72 characters. If there is a related issue, add `Fixes #12` or `Refs #12` in the footer.

```text
fix: sum process VRAM across all attached GPUs

Fixes #42
```

## 5. Open a pull request

```bash
git push -u origin feat/my-change
```

Open the pull request on GitHub with **`dev`** as the base branch. In the description, include:

- what changed and why
- how you tested it, including the hardware and runtime if relevant (for example, 2x A100 with vLLM)
- before and after output if the CLI display changed

If `dev` moves on while you are working, rebase your branch:

```bash
git fetch upstream          # use "origin" if you did not fork
git rebase upstream/dev
git push --force-with-lease
```

## License

By contributing, you agree that your contributions are licensed under the project's [MIT License](LICENSE).
