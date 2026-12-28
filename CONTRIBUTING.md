# Contributing to FormaMech

Thank you for helping build FormaMech.

## Development workflow

1. Use Python 3.11, 3.12, or 3.13 in a virtual environment.
2. Install the development dependencies with
   `python -m pip install -e ".[dev,geometry,cad-gpl,physics,fem,ml,verify,plot]"`.
3. Write a failing test before implementation.
4. Make the smallest change that passes, then improve without widening scope.
5. Run the complete local checks:

   ```bash
   python -m ruff check .
   python -m ruff format --check .
   python -m mypy --strict src/
   python -m mkdocs build --strict -f mkdocs.yml
   python -m pytest --cov=src/formamech --cov=src/piginot --cov-fail-under=90
   ```

Changes must preserve the geometry-agnostic source boundary and the isolation between
packaged code and disposable experiments. Do not weaken a verification threshold to
make a check pass, and do not describe numerical verification as experimental
validation.

Keep pull requests focused. Explain the behavior being changed, the tests run, and
any required check that could not run.

Keep implementation plans, agent reviews and intermediate run notes under
`.piginot-private/implementation/`, which is ignored by Git. Public documentation
should cover supported workflows, developer interfaces, limitations, licensing
and final results.

Historical step specifications and decision narratives remain available in Git
history. Run legacy gate audits from a full Git checkout; shallow clones need
their history fetched first. Those audits read the original committed documents
when their local working copies are absent, and fail if the required history
is unavailable. A source archive does not include that historical audit context.
