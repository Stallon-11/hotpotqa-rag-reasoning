# hotpotqa-rag-reasoning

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
python baseline_mistral_api.py ^
  --model mistral-small-latest ^
  --data data/splits/local_train_hard_200_seed2026.json ^
  --limit 200 ^
  --prompt-version minV1 ^
  --run-id small_minV1_200_run1 --execute
```

To preview without calling the API, remove `--execute` from the end of the command.

## 3. Change the Settings

Edit these arguments in the command above:

| Argument | Options |
| --- | --- |
| `--model` | `mistral-small-latest` or `ministral-14b-2512` |
| `--prompt-version` | `minV1`, `midV1`, or `longV1` |
| `--max-tokens` | Output token limit per answer. New runs default to 1024. Resume uses the limit saved in the run. |
| `--limit` | Try `5` questions first, then use `200` for the full run |
| `--data` | Path to the JSON dataset file |
| `--run-id` | An experiment name, such as `ministral_midV1_200_run1` |

**Use a new `--run-id` whenever you change the model, prompt, question count, or other experiment settings.**

To view the prompts:

```cmd
python baseline_mistral_api.py --list-prompts
```

## 4. View Results and Resume

Results are saved in `results/<run-id>/`:

- `metrics.json`: EM/F1 scores and the completed question count. A `status` of `COMPLETE` means all questions are finished.
- `records.json`: The model answer, reference answer, and scores for each question.

The terminal displays the full returned answer. A `[Truncated]` line means the API stopped at the length limit. The `truncated` count in `metrics.json` records these cases. Use the same token limit when comparing prompts, and a new run ID to try a larger limit.

If a run is interrupted, fix the error and run the exact same command again. The script will continue with the unfinished questions.
