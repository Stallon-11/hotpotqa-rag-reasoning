# How to Run

Open the VS Code terminal in the project folder and select **Command Prompt (CMD)**.

The prompt asks for `Step 1`, `Step 2`, `Step 3`, and `Final answer`; no `reasoning_effort` parameter is sent.

## 1. First-time Setup

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install openai python-dotenv ujson
```

Create a `.env` file in the project folder and add your API key. Do not commit this file.

```dotenv
MISTRAL_API_KEY=your_api_key_here
```

When you reopen the terminal, run `.venv\Scripts\activate.bat` before using the script.

## 2. Run an Experiment

The 200 training samples are already included. This command runs all 200 questions and **makes paid API calls**:

```cmd
python baseline_reasoning.py ^
  --model mistral-small-latest ^
  --data data/splits/local_train_hard_200_seed2026.json ^
  --limit 200 ^
  --prompt-version cotV1 ^
  --max-tokens 1024 ^
  --run-id small_cotV1_200_run1 --execute
```

To preview without calling the API, remove `--execute` from the end of the command.

## 3. Change the Settings

Edit these arguments in the command above:

| Argument | Options |
| --- | --- |
| `--model` | `mistral-small-latest` or `ministral-14b-2512` |
| `--prompt-version` | `cotV1` (default) |
| `--limit` | Try `5` questions first, then use `200` for the full run |
| `--max-tokens` | Output token limit; default `1024` |
| `--data` | Path to the JSON dataset file |
| `--run-id` | An experiment name, such as `ministral_cotV1_200_run1` |

**Use a new `--run-id` whenever you change the model, prompt, question count, or other experiment settings.**

To view the prompts:

```cmd
python baseline_reasoning.py --list-prompts
```

When comparing results, align the model, data, question count, output budget, and API settings. The original baseline uses `128` tokens and sets a reasoning option by default; this script uses `1024` tokens and omits that option.

## 4. View Results and Resume

Results are saved in `results/<run-id>/`:

- `metrics.json`: EM/F1 scores, completed question count, `parse_errors`, and `reasoning_warnings`. A `status` of `COMPLETE` means all questions were processed.
- `records.json`: Each question's reasoning, raw response, final answer, parsing error, reasoning warning, reference answer, and scores.
- `predictions.json`: Final answers in the official evaluation format.

Only the final answer is scored. It may follow `Final answer:` on the same line or on the next nonempty line. Repeated, missing, or out-of-order steps are recorded as `reasoning_warning`; they do not discard a clear final answer.

Missing, ambiguous, or truncated final answers are saved as empty predictions and score zero. The run continues with the next question. Results record `parser_version`; saved results from older versions must be rescored offline before resuming.

If a run is interrupted, fix the error and run the exact same command again. The script will continue with the unfinished questions.

## 5. Generate Bar Graphs

```cmd
python -m pip install matplotlib
python plot_results.py
```

The script reads saved results without API calls and saves two images in `plots/`:

- `reasoning_comparison.png`: Mistral Small with and without prompted reasoning, using the same completed questions within each prompt.
- `all_results.png`: All nine selected experiments, with completed question counts and partial runs marked.

To compare different runs, change the directory names in `RUNS` at the top of `plot_results.py`. Run the script again to refresh the graphs.
