Currently based on DeepSeek.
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

The results of this run are already in `results/local_direct_hard_200_run1/`. Running the command below again skips the questions that are already done, so it makes no API calls. Use a new `--run-id` for a new experiment.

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
| `concise_v1` | The previous short-answer prompt used by the existing hard run1/run2 results |
| `direct_short_v1` | Concise, complete final answers; no explanations, reasoning, citations or Markdown |

Inspect every built-in prompt without loading data or calling the API:

```bash
python baseline_local.py --list-prompts
```

Preview five hard Training questions with the selected prompt:

```bash
python baseline_local.py \
  --data data/splits/local_train_hard_200_seed2026.json \
  --limit 5 \
  --run-id hard_short_v1_smoke \
  --prompt-version direct_short_v1
```

Add `--execute` when you want to run that experiment. For a 200-question comparison,
use `--limit 200` and a new run ID for each prompt or repeat. Without
`--prompt-version`, the default remains `minV1`; it does not silently restore
the previous longer prompt. Existing hard run1/run2 use `concise_v1`, and hard run3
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
