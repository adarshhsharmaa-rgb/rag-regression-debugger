# Set up RAG Regression Debugger

Python 3.11 or newer is enough to run the debugger, the bundled neural ranker and the tests. You can run the project directly from a checkout without installing packages or downloading a model.

## Start the dashboard

```sh
git clone https://github.com/adarshhsharmaa-rgb/rag-regression-debugger.git
cd rag-regression-debugger
python --version
python -m ragdebug serve --suite demo/handbook/suite.json
```

If your Python command is `python3` or `py`, use it in place of `python` throughout this guide. If you downloaded the source ZIP, open a terminal in the extracted folder that contains `pyproject.toml` and run the last two commands.

Open [Release](http://127.0.0.1:8765/#release). The sample deliberately fails one of four checks. Select **artifact-retention.md** to see a repair that preserves the other three answers. The debugger leaves the source documents unchanged.

Press **Ctrl+C** in the terminal to stop the server. If port 8765 is busy, add `--port 8766` and use the URL printed in the terminal.

## Check the installation

Run these commands from the repository root.

```sh
python -m ragdebug diagnose pro-restore
python -m unittest discover -s tests -q
```

The first command should identify `reranking` in one replay and recover the 30-day answer from `pro-restore-guide`. The test run should finish with `OK`.

## Optional command-line installation

To use `ragdebug` outside the repository, install the package in a virtual environment. The handbook demo and experiments live in the source checkout.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\ragdebug.exe diagnose pro-restore
```

**macOS and Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/ragdebug diagnose pro-restore
```

## Optional local model

Start Ollama and check your installed model tags with `ollama list`. Replace the example tag below with one from your list. Stop the previous dashboard before restarting it on the same port.

```sh
python -m ragdebug serve --suite demo/handbook/suite.json --ollama qwen2.5-coder:7b
```

In **Investigate**, select **Ollama planner** to let the model choose rollbacks, or enable **Generate answers** to answer from the selected passages. Both options start off. The default dashboard works without Ollama.

See the [integration guide](docs/integration.md) to use your own documents and the [benchmark notes](docs/ollama.md) to reproduce the model comparison.
