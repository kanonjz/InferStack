# Contributing

Issues and pull requests are welcome. Keep changes small, explain operational impact, and add tests for behavior changes.

1. Create a virtual environment and run `pip install -e '.[dev,benchmark]'`.
2. Run `make lint test validate` before opening a pull request.
3. Use conventional, imperative commit subjects.
4. Never commit model weights, tokens, `.env`, or benchmark data containing prompts.

Performance claims must include the raw benchmark JSON, hardware/software inventory, model revision, vLLM configuration, prompt/output lengths, concurrency, warm-up procedure, and at least three trials.

