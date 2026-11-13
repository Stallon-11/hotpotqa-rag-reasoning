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
  --execute
```


v0.0001
