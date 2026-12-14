# hotpotqa-rag-reasoning

Multi-hop Open Question Answering and Retrieval-Augmented Generation (RAG) evaluation repository on **HotpotQA** using **Ministral-3-3B-Instruct-2512**, a QLoRA fine-tuned `90k` checkpoint, and **all-MiniLM-L6-v2** embeddings.

This repository is divided into two distinct experimental tracks:

* **Part I — RAG System & Ablation Evaluations (Kaggle Dual T4 GPUs):** Full-scale retrieval, context-filtering, and System 6 ablation pipelines (`Systems 1–6` and subtypes `6a–6h`) configured to run on Kaggle, write prediction files to `outputs/`, and score them with the official evaluation script.


* **Part II — Prompting & Reasoning Baselines (Local / API):** Controlled scripts for testing prompt ceilings—comparing direct answering against structured chain-of-thought (CoT) reasoning across prompt variants (`minV1`, `midV1`, `longV1`) and local checkpoints.

* **Part III — Closed-Book QLoRA Fine-Tuning:** Notebook and evaluation records for producing ministral-3-3b-hotpotqa-bf16-90000 (alongside 10k and 30k variants) on HotpotQA training subsets, with results stored in Fine-Tuning Results/.

---

# Part I: RAG System & Ablation Evaluations (Kaggle Notebook)

Use this track to run the end-to-end RAG pipelines (`Systems 1–6`) and System 6 one-factor ablations (`6a–6h`), generate prediction JSON files in the `outputs/` folder, and evaluate Exact Match (EM) and F1 scores. The pipeline is optimised for **Kaggle Notebooks** running on **dual NVIDIA T4 GPUs** (`GPU T4 x2`).

* **Kaggle Evaluation Notebook:** [hotpotqa-systems-evaluations](https://www.kaggle.com/code/stallonfernandes/hotpotqa-systems-evaluations)

## 1.1 Required Kaggle Dataset Inputs

Before executing any cells, attach all four datasets below to your Kaggle session via **Add Input** (the notebook will fail if any of these inputs are missing):

| Input | Purpose | Kaggle Dataset Link |
| --- | --- | --- |
| **Compiled VectorDB** | Pre-built Chroma vector index over the pooled HotpotQA corpus (`483,682` passages) | [stallonfernandes/hotpot-distractor-vector-db](https://www.kaggle.com/datasets/stallonfernandes/hotpot-distractor-vector-db) |
| **Base LLM (`Ministral-3-3B`)** | Local `Ministral-3-3B-Instruct-2512` weights used across Systems 1–4 and 6 | [stallonfernandes/ministral-3-3b-instruct-2512](https://www.kaggle.com/datasets/stallonfernandes/ministral-3-3b-instruct-2512) |
| **Fine-Tuned LLM (`90k` BF16)** | QLoRA fine-tuned `Ministral-3-3B` checkpoint (`90,000` training pairs) used in System 5 and ablation `6g` | [stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000](https://www.kaggle.com/datasets/stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000) |
| **HotpotQA Dataset** | HotpotQA distractor splits (`hotpot_dev_distractor_v1.json` and training files) | [stallonfernandes/hotpot-distractor-datatset](https://www.kaggle.com/datasets/stallonfernandes/hotpot-distractor-datatset)

 |

## 1.2 Sequence of Commands to Run the Notebook

Once all four datasets are attached and `GPU T4 x2` is selected in the notebook settings, execute the notebook cells in the following exact sequence:

1. **[STEP 1] Clean existing working directory** *(optional — skip if `/kaggle/working/hotpotqa-rag-reasoning` is already up to date)*:
```bash
%cd /kaggle/working/
!rm -rf hotpotqa-rag-reasoning

```


2. **[STEP 2] Clone the Git repository and enter the project directory**:
```bash
!git clone https://github.com/Stallon-11/hotpotqa-rag-reasoning.git
%cd /kaggle/working/hotpotqa-rag-reasoning

```


3. **[STEP 3] Install required Python packages**:
```bash
!pip install -r requirements.txt

```


4. **[STEP 4] Download datasets, build the vector index, and run the core RAG system evaluations**:
```bash
!python -m scripts.download_datasets
!python -m scripts.build_vector_db
!python -m scripts.run_pipeline --system 1
!python -m scripts.run_pipeline --system 3
!python -m scripts.run_pipeline --system 4
!python -m scripts.run_pipeline --system 5
!python -m scripts.run_pipeline --system 6

```


5. **[STEP 5] Run System 6 one-factor ablation tests (`6a` through `6h`)**:
```bash
# Ablation Test 6a (k=1, max similarity, Base, Direct)
!python -m scripts.run_pipeline --systems 6 --subtype a

# Ablation Test 6b (k=3, max similarity, Base, Direct — default)
!python -m scripts.run_pipeline --systems 6 --subtype b

# Ablation Test 6c (k=5, max similarity, Base, Direct)
!python -m scripts.run_pipeline --systems 6 --subtype c

# Ablation Test 6d (k=10, max similarity, Base, Direct)
!python -m scripts.run_pipeline --systems 6 --subtype d

# Ablation Test 6e (k=3, random ranking, Base, Direct)
!python -m scripts.run_pipeline --systems 6 --subtype e

# Ablation Test 6f (k=3, mean similarity, Base, Direct)
!python -m scripts.run_pipeline --systems 6 --subtype f

# Ablation Test 6g (k=3, max similarity, Fine-Tuned 90k, Direct)
!python -m scripts.run_pipeline --systems 6 --subtype g

# Ablation Test 6h (k=3, max similarity, Base, Chain-of-Thought)
!python -m scripts.run_pipeline --systems 6 --subtype h

```





## 1.3 Prediction Files & Official Evaluation Script

All generated prediction files are saved inside the `outputs/` folder (for example, `outputs/system_1.json`).

To score a prediction file against the HotpotQA ground-truth dataset using the evaluation module (enabling UTF-8 mode in PowerShell so special characters in Wikipedia titles parse cleanly):

```powershell
$env:PYTHONUTF8=1
python -m scripts.evaluation outputs\system_1.json dataset\hotpot_dev_distractor_v1.json

```

*(On Linux/macOS or inside a Kaggle terminal, set `export PYTHONUTF8=1` and use forward slashes: `python -m scripts.evaluation outputs/system_1.json dataset/hotpot_dev_distractor_v1.json`.)*

## 1.4 Evaluated RAG Systems & Ablations Reference

| Command Flag | Architecture / Variant | Evidence Source | Dev EM (%) | Dev F1 (%) |
| --- | --- | --- | --- | --- |
| `--system 1` | Closed-book baseline (parametric memory only) | None (`0` passages) | 13.98 | 20.32 |
| `--system 2` | Full supplied-context reader | Supplied (`10` paragraphs) | 45.63 | 59.06 |
| `--system 3` | Single-hop naive RAG (`all-MiniLM-L6-v2` + Chroma) | Pooled corpus (top-`3`) | 20.72 | 27.55 |
| `--system 4` | Multi-hop iterative RAG (up to `2` sequential hops) | Pooled corpus (`<6` passages) | 23.28 | 31.80 |
| `--system 5` | Parallel multi-query CoT RAG (fine-tuned `90k` model) | Pooled corpus (`<13` passages) | 16.85 | 25.74 |
| `--system 6` | Sentence-level similarity context filter (`k=3`) | Supplied (top-`3` of `10`) | 35.41 | 45.64 |
| `--systems 6 --subtype a–h` | System 6 one-factor ablations (`k`, ranking, weights, CoT) | Supplied (`500` train questions) | — | —

 |

---

# Part II: Prompting & Reasoning Baselines (Local / API Experiments)

Use this track to evaluate closed-book prompt ceilings and determine which prompting formats perform best—comparing direct answering (`baseline_mistral_api`) against structured step-by-step reasoning (`baseline_reasoning`) across minimal, medium, and detailed prompt templates (`minV1`, `midV1`, `longV1`).

## 2.1 First-Time Local Setup

Create a local virtual environment and install the API client dependencies:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install openai python-dotenv ujson

```

Create a `.env` file in the project root and add your API key (do not commit this file):

```dotenv
MISTRAL_API_KEY=your_api_key_here

```

Whenever you reopen the terminal, activate the environment before running scripts:

```cmd
.venv\Scripts\activate.bat

```

## 2.2 Running Prompting & Baseline Scripts

Run all commands from the project root. Experiment and data-preparation scripts live in `scripts/`, sharing utilities in `src/`. By default, the four experiment commands run in **preview mode**; append `--execute` to send live requests.

| Command | Purpose |
| --- | --- |
| `python -m scripts.baseline_mistral_api` | Answer questions directly with the Mistral API (`minV1`, `midV1`, `longV1`) |
| `python -m scripts.baseline_reasoning` | Generate structured step-by-step chain-of-thought reasoning with the Mistral API |
| `python -m scripts.baseline_local` | Run the original DeepSeek API baseline |
| `python -m scripts.run_ministral_reasoning --model-dir "path/to/checkpoint"` | Run a local Ministral checkpoint on a CUDA GPU |
| `python -m scripts.prepare_data` | Download HotpotQA and write the evaluation data and training sample |
| `python -m scripts.prepare_hard_subset` | Create a reproducible sample of hard training questions |

The 200 hard training samples are already included in the repository. The command below evaluates all 200 questions using direct prompting and **makes paid API calls**:

```cmd
python -m scripts.baseline_mistral_api ^
  --model mistral-small-latest ^
  --data data/splits/local_train_hard_200_seed2026.json ^
  --limit 200 ^
  --prompt-version minV1 ^
  --run-id small_minV1_200_run1 --execute

```

To preview formatted prompts without calling the API, omit `--execute` from the command.

## 2.3 Prompt Variants & Experiment Settings

Modify these flags to test different models, prompt ceilings, or dataset splits:

| Argument | Options & Usage |
| --- | --- |
| `--model` | `mistral-small-latest` or `ministral-14b-2512` |
| `--prompt-version` | `minV1` (minimal instruction), `midV1` (concise normalised answer rules), or `longV1` (detailed formatting rules)

 |
| `--limit` | Try `5` questions first for verification, then `200` for the full benchmark run |
| `--data` | Path to the JSON dataset file |
| `--run-id` | Unique experiment identifier (e.g. `ministral_midV1_200_run1`) |

**Always assign a new `--run-id` whenever you change the model, prompt version, question count, or other experiment settings.**

To inspect the exact text of the available prompt templates:

```cmd
python -m scripts.baseline_mistral_api --list-prompts

```

## 2.4 Viewing Results & Resuming Runs

Outputs for prompting and API baselines are written to `results/<run-id>/`:

* `metrics.json`: Exact Match (EM) and F1 scores alongside the completed question count (`"status": "COMPLETE"` indicates all questions have finished).
* `records.json`: Per-question model predictions, reference answers, and individual scores.

If a run is interrupted, resolve the issue and re-run the exact same command; the script will automatically resume from the remaining unfinished questions.

---

# Part III: Closed-book fine-tuning (Google Colab)

## 3.1 Check the saved predictions

Each checkpoint answered the same 7,405 HotpotQA Dev questions using the `midV1` prompt and the question alone. Each linked score below gives **answer EM / F1 (%)** and opens the corresponding prediction file in `outputs/`.

| Epoch | 10,000 pairs | 30,000 pairs | 90,000 pairs |
| --- | --- | --- | --- |
| 1 | [18.10 / 26.50](outputs/finetune_10000x1.json) | [18.65 / 27.43](outputs/finetune_30000x1.json) | [19.74 / 28.55](outputs/finetune_90000x1.json) |
| 2 | [17.91 / 26.70](outputs/finetune_10000x2.json) | [19.08 / 27.94](outputs/finetune_30000x2.json) | [19.99 / 29.03](outputs/finetune_90000x2.json) |
| 3 | [17.84 / 26.51](outputs/finetune_10000x3.json) | [19.12 / 27.62](outputs/finetune_30000x3.json) | [20.28 / 29.01](outputs/finetune_90000x3.json) |
| 4 | N/A | N/A | [19.96 / 28.48](outputs/finetune_90000x4.json) |
| 5 | N/A | N/A | [19.28 / 27.57](outputs/finetune_90000x5.json) |

In `finetune_<pairs>x<epoch>.json`, `epoch` is the checkpoint number within a run. For example, `finetune_90000x3.json` comes from epoch 3 of the five-epoch run on 90,000 distinct pairs.

To check this file without a GPU, follow the local setup in [Section 1.3](#13-prediction-files--official-evaluation-script) to obtain the full Dev file and install `ujson`. From the repository root, run

```bash
python -X utf8 -m scripts.evaluation outputs/finetune_90000x3.json dataset/hotpot_dev_distractor_v1.json
```

The expected answer scores are **20.28% EM** and **29.01% F1**. Use the `em` and `f1` fields. The model predicts answers only, so the supporting fact lists (`sp`) are empty.

## 3.2 Reproduce the training runs

Open [Fine_tune_Allin1_final.ipynb](notebooks/Fine_tune_Allin1_final.ipynb) in Google Colab and select a GPU runtime. The reported runs used one NVIDIA L4. Change the following four settings in the notebook before selecting **Runtime > Run all**.

| Setting | Notebook default | Reported runs |
| --- | --- | --- |
| `EPOCHS_10K` | 1 | 3 |
| `EPOCHS_30K` | 0 | 3 |
| `EPOCHS_90K` | 0 | 5 |
| `TRAIN_BATCH_SIZE` | 8 | 32 |

Keep `HOTPOTQA = True`, `EVAL_BATCH_SIZE = 64`, `USE_GRADIENT_CHECKPOINTING = False`, `RUN_OFFICIAL_DEV = True` and `OFFICIAL_DEV_RUN = "all"`. Authorise Google Drive access when prompted. The plan should show three training runs and 11 checkpoints.

Setting an epoch count to zero skips that scale. Each run has one linear learning-rate schedule. If you only need the 90,000-pair run, set the first two epoch counts to zero and leave `EPOCHS_90K = 5`. Reducing this to three epochs would change the learning rate before the `90000x3` checkpoint.

The notebook shuffles 90,447 training examples once (seed 2026) and reserves the last 447 for internal evaluation. The three runs use the first 10,000, 30,000 and 90,000 pairs of that same shuffle. Each starts from the same 4-bit model and trains rank-16 QLoRA adapters on the language model's attention layers. Only answer tokens contribute to the loss.


Evaluation uses greedy decoding with a limit of 128 new tokens and the official HotpotQA answer scoring functions. The [recorded run plan](https://github.com/Stallon-11/hotpotqa-rag-reasoning/blob/906a76b54db0c4db0113255a74013b09c31abbce/Result/plan.json) includes the model and dataset revisions, prompt, package versions and holdout IDs.

## 3.3 Locate the results

The last cell prints the path to `results.zip` under `MyDrive/hotpotqa_train_holdout447/`.

* `official_dev_comparison.csv` contains scores on all 7,405 Dev questions for each evaluated checkpoint.
* To recreate the files linked in Section 3.1, copy each `<pairs>x<epoch>/official_dev/predictions.json` from the archive to `outputs/finetune_<pairs>x<epoch>.json` in the repository.
* `epoch_comparison.csv`, `pairwise_comparison.csv` and each run's `answers.csv` cover the 447 questions held out from the training split.
