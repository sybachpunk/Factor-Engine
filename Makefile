.PHONY: data report test clean

data:
	uv run python scripts/run_all.py --data

report:
	uv run python scripts/run_all.py --report

test:
	uv run pytest

# Generated Python caches and build leftovers only; downloaded data and reports are kept.
clean:
	uv run python -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in [*pathlib.Path('.').rglob('__pycache__'), *pathlib.Path('src').glob('*.egg-info'), pathlib.Path('.pytest_cache'), pathlib.Path('.hypothesis')] if '.venv' not in p.parts]"
