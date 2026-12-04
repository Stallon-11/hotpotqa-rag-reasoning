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

Run the commands from the project root. Experiment and data-preparation commands live in `scripts/`. The baselines share code in `src/`. The four experiment commands preview the request by default. Add `--execute` to run the chosen model.

| Command | Purpose |
| --- | --- |
| `python -m scripts.baseline_mistral_api` | Answer questions directly with the Mistral API |
| `python -m scripts.baseline_reasoning` | Generate structured reasoning with the Mistral API |
| `python -m scripts.baseline_local` | Run the original DeepSeek API baseline |
| `python -m scripts.run_ministral_reasoning --model-dir "path/to/checkpoint"` | Run a local Ministral checkpoint on a CUDA GPU |
| `python -m scripts.prepare_data` | Download HotpotQA and write the evaluation data and training sample |
| `python -m scripts.prepare_hard_subset` | Create a reproducible sample of hard training questions |

The 200 training samples are already included. This command runs all 200 questions and **makes paid API calls**:

```cmd
python -m scripts.baseline_mistral_api ^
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
| `--limit` | Try `5` questions first, then use `200` for the full run |
| `--data` | Path to the JSON dataset file |
| `--run-id` | An experiment name, such as `ministral_midV1_200_run1` |

**Use a new `--run-id` whenever you change the model, prompt, question count, or other experiment settings.**

To view the prompts:

```cmd
python -m scripts.baseline_mistral_api --list-prompts
```

## 4. View Results and Resume

Results are saved in `results/<run-id>/`:

- `metrics.json`: EM/F1 scores and the completed question count. A `status` of `COMPLETE` means all questions are finished.
- `records.json`: The model answer, reference answer, and scores for each question.

If a run is interrupted, fix the error and run the exact same command again. The script will continue with the unfinished questions.
