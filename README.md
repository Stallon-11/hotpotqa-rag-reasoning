### Mistral API baseline

`baseline_mistral_api.py` is a complete copy of the original baseline adapted for
Mistral. It keeps the same prompts, question selection, answer scoring, output
files, preview mode, and resume checks. The original DeepSeek entry point remains
`baseline_local.py`. Historical DeepSeek results remain on `develop-baseline`;
this branch starts with an empty `results/` directory for new Mistral experiments.

The Mistral version uses the existing `openai` client with
`https://api.mistral.ai/v1`, reads `MISTRAL_API_KEY` from the project-root `.env`,
and defaults to `mistral-small-latest`. It sends `reasoning_effort="none"`,
`temperature=0`, and `max_tokens=128`. `--model` can select another model that
supports this request configuration. The `latest` model alias may change over
time; use a supported fixed model ID when an experiment needs a fixed version.

Official references: [OpenAI-compatible client](https://docs.mistral.ai/resources/migration-guides),
[model quickstart](https://docs.mistral.ai/inference/quickstarts/send-your-first-request),
and [reasoning parameter](https://docs.mistral.ai/inference/conversations/reasoning).

For Windows **Command Prompt (CMD)**, run from the project directory. Create the
virtual environment only if it does not already exist:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install openai python-dotenv ujson datasets
```

Create `.env` alongside the Python scripts, using `.env.example` as a template:

```dotenv
MISTRAL_API_KEY=your_mistral_api_key_here
```

Keep the real key only in your local `.env`, which is already ignored by Git.
The Mistral script does not use `DEEPSEEK_API_KEY`.

List prompts and preview five hard Training questions without an API call or key:

```cmd
python baseline_mistral_api.py --list-prompts
python baseline_mistral_api.py --data data/splits/local_train_hard_200_seed2026.json --limit 5 --run-id mistral_minV1_smoke_01 --prompt-version minV1
```

The preview prints the selected count, first question, and prompt, then exits.
To actually run those five questions, add `--execute` (**paid API calls**):

```cmd
python baseline_mistral_api.py --data data/splits/local_train_hard_200_seed2026.json --limit 5 --run-id mistral_minV1_smoke_01 --prompt-version minV1 --execute
```

For the 200-question experiment, use a different run ID:

```cmd
python baseline_mistral_api.py --data data/splits/local_train_hard_200_seed2026.json --limit 200 --run-id mistral_minV1_hard200_01 --prompt-version minV1 --execute
```

Results are written to `results/<run-id>/` as `config.json`, `records.json`,
`predictions.json`, and `metrics.json`. Check `metrics.json` for `status: COMPLETE`
and the expected `completed` count. If a request fails, repeat the exact command
to resume saved answers. A different provider, model, prompt, dataset, or selected
question list requires a new run ID; do not reuse a DeepSeek run ID for Mistral.
The API key is never saved in result configuration.

The same `minV1`, `midV1`, `longV1`, `--prompt`, and `--prompt-file` options described
below apply to both entry points. To change prompt versions, also choose a new
run ID. Offline tests cover both providers and make no real API requests:

```cmd
python -B -m unittest discover -s tests -v
```

### Original DeepSeek baseline

The following instructions refer to DeepSeek; historical result files are on `develop-baseline`.
Please create a .env file and put your DeepSeek API key in it (don't commit it or share it in the group chat).
Baseline (with a minimal system prompt).

### First time setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install openai python-dotenv ujson datasets
```

The hard-only 200-question training subset is already in `data/splits/`, so you don't need to rebuild it. To regenerate it, delete the two `local_train_hard_200_seed2026*` files first (the script refuses to overwrite them):

```bash
python prepare_hard_subset.py
```

The full Dev set (`data/raw/hotpot_dev_fullwiki_v1.json`) comes from `prepare_data.py`. You only need it for the final Dev run.

### Run the baseline

Without `--execute` it's only a preview. With `--execute` it calls the API and costs money.

Historical results for this command are retained on `develop-baseline`, not in this branch. Running it here with `--execute` makes paid API calls when no local answers have been saved. Repeating an identical run skips saved answers; use a new `--run-id` for a new experiment.

```bash
python baseline_local.py \
  --data data/splits/local_train_hard_200_seed2026.json \
  --limit 200 \
  --run-id local_direct_hard_200_run1 \
  --prompt-version midV1 \
  --execute
```

### Choose a prompt version

Use `--prompt-version` (or its alias `--prompt`) to select a fixed system prompt:

| Version | Purpose |
| --- | --- |
| `minV1` (default) | Exactly `answers questions`, preserving the current minimal baseline |
| `midV1` | The previous short-answer prompt used by the historical hard run1/run2 results |
| `longV1` | Concise, complete final answers; no explanations, reasoning, citations or Markdown |

Inspect every built-in prompt without loading data or calling the API:

```bash
python baseline_local.py --list-prompts
```

Preview five hard Training questions with the selected prompt:

```bash
python baseline_local.py \
  --data data/splits/local_train_hard_200_seed2026.json \
  --limit 5 \
  --run-id hard_longV1_smoke \
  --prompt-version longV1
```

Add `--execute` when you want to run that experiment. For a 200-question comparison,
use `--limit 200` and a new run ID for each prompt or repeat. Without
`--prompt-version`, the default remains `minV1`; it does not silently restore
the previous longer prompt. Historical hard run1/run2 use `midV1`, and hard run3
uses `minV1`.

To try your own prompt, create a UTF-8 text file and pass it instead:

```bash
python baseline_local.py \
  --data data/splits/local_train_hard_200_seed2026.json \
  --limit 5 --run-id hard_custom_smoke \
  --prompt-file prompts/my_prompt.txt
```

The example file is user-supplied. Relative prompt paths are resolved from the
project directory, not the terminal's current directory. `--prompt-file` and
`--prompt-version` are mutually exclusive. The file is used as literal system text;
it is not a template and receives no gold answers or other dataset fields.

New runs save `prompt_version`, `prompt_source`, `prompt_sha256` and the full `prompt`
text in `config.json`. Changing the prompt cannot resume the same run ID. Old runs
without the new metadata can still resume when the exact prompt and all existing
settings match; their original config files are preserved.

Prompt experiments should use the fixed Training subset. Keep the model, selected
questions and generation settings matched; choose the final configuration before
evaluating the complete Fullwiki Dev. No prompt is guaranteed to improve the score.

### Offline prompt tests

```bash
python -B -m unittest discover -s tests -v
```

These use mocks and temporary files, require no valid API key, and send no real
API requests.

v0.0002
