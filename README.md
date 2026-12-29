# AgentArena

A local benchmark for AI agents. It gives each agent the same tasks and tools, then grades answers and tool use with deterministic rules.

## Run it (Windows)

```bat
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m benchmark.run
.venv\Scripts\python -m streamlit run dashboard\app.py
```

For a local model, install Ollama, pull a model and add `--model <name>` to `benchmark.run`.

## How it works

`tasks -> runner -> agent -> tool registry -> evaluator -> SQLite -> dashboard`

- **Agents:** `baseline` (always declines), `rules` (keyword routing), `ollama` (local LLM).
- **Tools:** calculator (no `eval`), BM25 document search, fixed-operation CSV analyzer.
- **Tasks:** 36 across six categories; the sixth of each is marked held out.
- **Passing** needs a correct answer and correct tool use.

## Results

| Agent | Passed | Correct answers |
|---|---|---|
| baseline | 2/36 | 6/36 |
| rules | 21/36 | 23/36 |
| ollama:qwen3.5:4b | 11/36 | 16/36 |

## Limitations

- The tasks and the rule agent have the same author, so its score is optimistic and "held out" is not a blind test.
- The corpus is tiny and clean.
- Keyword grading can pass an answer that copies a whole passage.
- Tool traces are not saved, and there is no overall time limit per task.
- The model result is one run of qwen3.5:4b (Ollama 0.40.26); run-to-run variation is unmeasured.
- The model passed fewer tasks than the keyword rules and none of the multi-step tasks.
