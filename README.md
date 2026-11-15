### Mistral API baseline

`baseline_mistral_api.py` adapts the original baseline for Mistral. It keeps the
same prompts, question selection, answer scoring, output
files, preview mode, and resume checks. The original DeepSeek entry point remains
`baseline_local.py`. Historical DeepSeek results remain on `develop-baseline`;
this branch contains existing Mistral experiments in `results/`.

The program reads the questions and settings, then previews them. With `--execute`,
it checks the saved configuration, requests each missing answer, scores it with
the official EM/F1 evaluator, and saves the results. Configuration checks prevent
different experiments from being mixed. Saving after each answer lets an
interrupted run continue without requesting completed answers again.

The separate `tests/` unit tests are not needed to run the baseline and have been
removed. The experiment data, saved results, and official evaluator
(`tools/hotpot_evaluate_v1.py`) are retained: EM/F1 evaluation is part of the
experiment itself.

The Mistral version uses the existing `openai` client with
`https://api.mistral.ai/v1`, reads `MISTRAL_API_KEY` from the project-root `.env`,
and defaults to `mistral-small-latest`. It sends `temperature=0`; `--max-tokens`
controls the output budget and still defaults to 128 for existing experiments.
`--reasoning-effort` (alias `--reasoning_effort`) controls the reasoning parameter.
Its default is `auto`: Small 4 / Medium 3.5 use `none`, Large 4 uses `low`, and
Ministral / unrecognized models omit the parameter. Existing Small and Ministral
commands retain their previous request settings and can resume matching runs.
The `latest` model alias may change over time; use a supported fixed model ID when
an experiment needs a fixed version.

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

To run the same 200 questions with Ministral 14B, use a separate run ID for each
prompt. These commands make paid API calls:

```cmd
python baseline_mistral_api.py --model ministral-14b-2512 --data data/splits/local_train_hard_200_seed2026.json --limit 200 --run-id ministral_14b_minV1_hard200_run1 --prompt-version minV1 --execute
python baseline_mistral_api.py --model ministral-14b-2512 --data data/splits/local_train_hard_200_seed2026.json --limit 200 --run-id ministral_14b_midV1_hard200_run1 --prompt-version midV1 --execute
python baseline_mistral_api.py --model ministral-14b-2512 --data data/splits/local_train_hard_200_seed2026.json --limit 200 --run-id ministral_14b_longV1_hard200_run1 --prompt-version longV1 --execute
```

### Compare reasoning settings

Choose the setting with `--reasoning-effort`:

| Setting | Meaning |
| --- | --- |
| `auto` (default) | Choose the model-specific default described above |
| `omit` | Do not send the parameter; the provider chooses its default, which may include reasoning |
| `none` | Explicit minimal-thinking mode without thinking chunks on supported Small / Medium models |
| `low`, `medium`, `high` | Explicit reasoning effort, where supported by the selected model |

The script checks known model capabilities before loading data or making requests:

| Model IDs / aliases | Explicit API values supported by this script |
| --- | --- |
| `mistral-small-2603`, `mistral-small-latest` | `none`, `high` |
| `mistral-medium-3-5`, `mistral-medium-3`, `mistral-medium-latest` | `none`, `high` |
| `mistral-large-4`, `mistral-large-4-0`, `mistral-large-latest` | `low`, `medium`, `high` |
| `ministral-*` | No explicit effort: use `auto` or `omit` |

For other models, `auto` omits the parameter and an explicit value is forwarded
without a local capability guarantee. Check the provider's model documentation.
`omit` never means "reasoning off". Large 4 has no `none` mode, and the hosted
Ministral models cannot be used for a `none` versus `high` toggle experiment.

For a matched comparison, keep the model, questions, prompt, temperature, and
output budget identical, and change only the reasoning setting and run ID.
For example, these Windows CMD commands compare the same 200 hard questions with
the same fixed Small 4 model and `minV1` prompt (**paid API calls**):

```cmd
python baseline_mistral_api.py --model mistral-small-2603 --reasoning-effort none --max-tokens 4096 --data data/splits/local_train_hard_200_seed2026.json --limit 200 --run-id small2603_minV1_none_hard200_run1 --prompt-version minV1 --execute
python baseline_mistral_api.py --model mistral-small-2603 --reasoning-effort high --max-tokens 4096 --data data/splits/local_train_hard_200_seed2026.json --limit 200 --run-id small2603_minV1_high_hard200_run1 --prompt-version minV1 --execute
```

Repeat with `midV1` or `longV1` and new run IDs to compare those prompts. Remove
`--execute` to preview. The 4096-token budget is a starting point, not a guarantee
that every answer fits. Reasoning consumes output tokens; check `truncated` and
`empty`, and use the same revised budget in both arms if needed. A larger cap
permits more billed output tokens. The old 128-token results use a different
budget and should not be treated as matched controls for these runs.

Only final-answer text is scored and stored as `prediction`. The parser accepts
plain text or thinking/text chunk lists and excludes thinking chunks from
`records.json` and `predictions.json`. Thinking-only responses are recorded as
empty answers; length-limited responses remain visible in `truncated`.

Results are written to `results/<run-id>/` as `config.json`, `records.json`,
`predictions.json`, and `metrics.json`. Check `metrics.json` for `status: COMPLETE`
and the expected `completed` count. If a request fails, the script saves partial
results and exits with code 1. Fix the reported error before repeating the exact
command to resume saved answers. A different provider, model, effective reasoning
setting, output token budget, prompt, dataset, or selected question list requires
a new run ID; do not reuse a DeepSeek run ID for Mistral. The config records the
effective `reasoning_effort` (`null` means omitted) and `max_tokens`, so equivalent
settings such as `auto` and explicit `none` on Small can resume the same run.
The API key is never saved in result configuration.

The same `minV1`, `midV1`, `longV1`, `--prompt`, and `--prompt-file` options described
below apply to both entry points. To change prompt versions, also choose a new
run ID. Use the `--list-prompts` and five-question preview commands above to check
the prompt and data selection without making API requests.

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

### Check the setup without API calls

```bash
python baseline_local.py --list-prompts
python baseline_local.py --data data/splits/local_train_hard_200_seed2026.json --limit 5 --prompt-version minV1
```

These commands require no API key. The preview checks the data and selected
settings; it does not verify a live API response or calculate experiment scores.

v0.0002
