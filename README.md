# hotpotqa-rag-reasoning

Multi-hop Open Question Answering and Retrieval-Augmented Generation (RAG) evaluation repository on **HotpotQA** using **Ministral-3-3B-Instruct-2512**, the QLoRA fine-tuned **`ministral-3-3b-hotpotqa-bf16-90000`** checkpoint, and **all-MiniLM-L6-v2** embeddings.

This repository is divided into three distinct experimental tracks:

* **Part I — RAG System & Ablation Evaluations (Kaggle Dual T4 GPUs / Google Colab / Local Notebook):** Full-scale retrieval, context-filtering, and System 6 ablation pipelines (`Systems 1–6` and subtypes `6a–6h`) configured to run on Kaggle (or via Google Colab / `notebook/HotPotQA_Systems_evaluations.ipynb`), write final prediction files to `hotpotqa-rag-reasoning/outputs/`, and score them with the official evaluation script.
* **Part II — Prompting & Reasoning Baselines (Local / API):** Controlled scripts for testing prompt ceilings—comparing direct answering against structured chain-of-thought (CoT) reasoning across prompt variants (`minV1`, `midV1`, `longV1`) and local checkpoints.
* **Part III — Closed-Book QLoRA Fine-Tuning:** Notebook and evaluation records for producing **`ministral-3-3b-hotpotqa-bf16-90000`** (alongside `10k` and `30k` variants) on HotpotQA training subsets, with results stored in `Fine-Tuning Results/`.

---

# Part I: RAG System & Ablation Evaluations (Kaggle / Google Colab)

Use this track to run the end-to-end RAG pipelines (`Systems 1–6`) and System 6 one-factor ablations (`6a–6h`), generate final prediction JSON files in the `hotpotqa-rag-reasoning/outputs/` folder, and evaluate Exact Match (EM) and F1 scores. The pipeline is optimised for **Kaggle Notebooks** running on **dual NVIDIA T4 GPUs** (`GPU T4 x2`) so that batches can be processed in parallel across both GPUs.

* **Kaggle Evaluation Notebook (Recommended — Dual T4 Parallel Batching):** [hotpotqa-systems-evaluations](https://www.kaggle.com/code/stallonfernandes/hotpotqa-systems-evaluations)
* **Google Colab Notebook (Single T4 GPU):** [HotPotQA Systems Evaluations (Colab)](https://colab.research.google.com/drive/1MO3PI5yAiYs5wbM0Zh6mNCHNFgTVTfU_?usp=sharing)
* **Local / Repository Notebook:** `notebook/HotPotQA_Systems_evaluations.ipynb`

> **Hardware, Colab & Non-Kaggle Configuration Note:**
> * **Google Colab Setup:** You can also run the evaluations on Google Colab using the linked notebook above—make sure to select a **T4 GPU** runtime (`Runtime > Change runtime type > Hardware accelerator: T4 GPU`). Note that because the pipeline is optimised for Kaggle's **dual T4 GPUs** (`GPU T4 x2`) to process batches in parallel, running on a single T4 GPU in Colab will be slower than on Kaggle.
> * **Local Notebook & Single-GPU Compatibility:** If you prefer not to use Kaggle or Colab, you can run the local notebook located at `notebook/HotPotQA_Systems_evaluations.ipynb`. While execution on a single GPU should work, it has not been extensively tested; if running in a non-Kaggle environment, expect potential path, configuration, or hardware bugs and errors.
> * **Updating `src/config.py`:** By default, `hotpotqa-rag-reasoning/src/config.py` points to Kaggle input paths (`/kaggle/input/datasets/stallonfernandes/...`). If you are **not** running on Kaggle, update `PathConfig` and `VectorDBConfig` in `hotpotqa-rag-reasoning/src/config.py` to point to your local directories instead:
> * `dataset_directory`: switch from `Path("/kaggle/input/datasets/stallonfernandes/hotpot-distractor-datatset")` to `ROOT_DIRECTORY / "dataset"` (or your local HotpotQA directory).
> * `mistral_3_3b_instruct_directory` & `mistral_3_3b_FT_directory`: point to your local base (`Ministral-3-3B-Instruct-2512`) and fine-tuned (`ministral-3-3b-hotpotqa-bf16-90000`) model weight paths (or set the `MISTRAL_MODEL_DIR` environment variable).
> * `kaggle_db_path` / `db_path`: ensure `VectorDBConfig` resolves to your local `ROOT_DIRECTORY / "chroma_db"` directory.
> 
> 
> 
> 

## 1.1 Required Kaggle Dataset Inputs

When running on Kaggle (or using `scripts.initialise_notebook`), the pipeline relies on the following four Kaggle datasets (attach them via **Add Input** if running directly inside a Kaggle Notebook session):

| Input | Purpose | Kaggle Dataset Link |
| --- | --- | --- |
| **Compiled VectorDB** | Pre-built Chroma vector index over the pooled HotpotQA corpus (`483,682` passages) | [stallonfernandes/hotpot-distractor-vector-db](https://www.kaggle.com/datasets/stallonfernandes/hotpot-distractor-vector-db) |
| **Base LLM (`Ministral-3-3B-Instruct-2512`)** | Local base model weights used across Systems 1–4 and 6 | [stallonfernandes/ministral-3-3b-instruct-2512](https://www.kaggle.com/datasets/stallonfernandes/ministral-3-3b-instruct-2512) |
| **Fine-Tuned LLM (`ministral-3-3b-hotpotqa-bf16-90000`)** | Fine-tuned BF16 checkpoint (`90,000` training pairs) used in System 5 and ablation `6g` | [stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000](https://www.kaggle.com/datasets/stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000) |
| **HotpotQA Dataset** | HotpotQA distractor splits (`hotpot_dev_distractor_v1.json` and training files) | [stallonfernandes/hotpot-distractor-datatset](https://www.kaggle.com/datasets/stallonfernandes/hotpot-distractor-datatset) |

## 1.2 Sequence of Commands to Run the Notebook

Once `GPU T4 x2` is selected in Kaggle (or `T4 GPU` in Google Colab, with the four datasets attached if running on Kaggle), execute the notebook cells in the following exact sequence:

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

4. **[STEP 4] Initialise the environment (download LLMs, datasets, and pre-compiled VectorDB) and run the core RAG system evaluations**:
> Running `python -m scripts.initialise_notebook` automatically downloads the required LLM model files, HotpotQA datasets, and the pre-compiled VectorDB from Kaggle. Because it fetches the pre-compiled index directly, **you do not need to run `scripts.download_datasets` or `scripts.build_vector_db**` when using this initialisation script.



```bash
!python -m scripts.initialise_notebook
!python -m scripts.run_pipeline --system 1
!python -m scripts.run_pipeline --system 3
!python -m scripts.run_pipeline --system 4
!python -m scripts.run_pipeline --system 5
!python -m scripts.run_pipeline --system 6

```

*(Note: If you prefer to build or rebuild the dataset and Chroma index manually from scratch instead of using `scripts.initialise_notebook`, run `python -m scripts.download_datasets` followed by `python -m scripts.build_vector_db --rebuild`.)*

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

# Ablation Test 6g (k=3, max similarity, Fine-Tuned ministral-3-3b-hotpotqa-bf16-90000, Direct)
!python -m scripts.run_pipeline --systems 6 --subtype g

# Ablation Test 6h (k=3, max similarity, Base, Chain-of-Thought)
!python -m scripts.run_pipeline --systems 6 --subtype h

```

## 1.3 Prediction Files & Official Evaluation Script

All final prediction files are saved inside `hotpotqa-rag-reasoning/outputs/` (i.e. `outputs/` relative to the repository root, such as `hotpotqa-rag-reasoning/outputs/system_1.json`).

To score a prediction file from the `hotpotqa-rag-reasoning/` project root against the HotpotQA ground-truth dataset using the evaluation module (enabling UTF-8 mode in PowerShell so special characters in Wikipedia titles parse cleanly):

```powershell
$env:PYTHONUTF8=1
python -m scripts.evaluation outputs\system_1.json dataset\hotpot_dev_distractor_v1.json

```

*(On Linux/macOS or inside a Kaggle/Colab terminal, set `export PYTHONUTF8=1` and use forward slashes: `python -m scripts.evaluation outputs/system_1.json dataset/hotpot_dev_distractor_v1.json`.)*

## 1.4 Evaluated RAG Systems & Ablations Reference

| Command Flag | Architecture / Variant | Evidence Source | Dev EM (%) | Dev F1 (%) |
| --- | --- | --- | --- | --- |
| `--system 1` | Closed-book baseline (parametric memory only) | None (`0` passages) | 13.98 | 20.32 |
| `--system 2` | Full supplied-context reader | Supplied (`10` paragraphs) | 45.63 | 59.06 |
| `--system 3` | Single-hop naive RAG (`all-MiniLM-L6-v2` + Chroma) | Pooled corpus (top-`3`) | 20.72 | 27.55 |
| `--system 4` | Multi-hop iterative RAG (up to `2` sequential hops) | Pooled corpus (`<6` passages) | 23.28 | 31.80 |
| `--system 5` | Parallel multi-query CoT RAG (`ministral-3-3b-hotpotqa-bf16-90000`) | Pooled corpus (`<13` passages) | 16.85 | 25.74 |
| `--system 6` | Sentence-level similarity context filter (`k=3`) | Supplied (top-`3` of `10`) | 35.41 | 45.64 |
| `--systems 6 --subtype a–h` | System 6 one-factor ablations (`k`, ranking, weights, CoT) | Supplied (`500` train questions) | — | — |

---

# Part II: Prompting & Reasoning Baselines (Local / API Experiments)

We compared direct answers with structured reasoning on the same [200 hard HotpotQA training questions](data/splits/local_train_hard_200_seed2026.json) (seed 2026). The model received only the prompt and question. Both methods used `mistral-small-latest`, temperature 0 and a limit of 1,024 output tokens per question.

**To check the scores in the [V1.1 plot](plots/v1_1_results.png), follow Sections 2.1 and 2.2.** You can do this locally without an API key, GPU or dataset download. To [generate new reasoning results](#24-generate-new-reasoning-results-with-the-mistral-api), follow Sections 2.1, 2.3 and 2.4.

## 2.1 Local setup

For a fresh checkout, clone the branch containing the [saved reasoning results](outputs/reasoning/). If you already have the repository, switch to `develop` and run the commands from the repository root.

```sh
git clone --branch develop https://github.com/Stallon-11/hotpotqa-rag-reasoning.git
cd hotpotqa-rag-reasoning
```

Use Python 3.10 or later. Create the virtual environment once and activate it whenever you open a new terminal.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2.2 Reproduce the saved scores

Install the evaluation dependency and run [scripts/evaluation.py](scripts/evaluation.py) once per variant. Each command takes a saved prediction file followed by the matching 200-question dataset.

```sh
python -m pip install ujson
python -X utf8 -m scripts.evaluation outputs/reasoning/minV1.1/predictions.json data/splits/local_train_hard_200_seed2026.json
python -X utf8 -m scripts.evaluation outputs/reasoning/midV1.1/predictions.json data/splits/local_train_hard_200_seed2026.json
python -X utf8 -m scripts.evaluation outputs/reasoning/longV1.1/predictions.json data/splits/local_train_hard_200_seed2026.json
```

Read `em` (exact match) and `f1` (answer token overlap). Multiply each by 100 and round to two decimals to compare with the plot. The `sp_*` and `joint_*` scores are zero because these runs predict answers only.

| Reasoning run | Questions | Answer EM (%) | Answer F1 (%) |
| --- | ---: | ---: | ---: |
| [minV1.1](outputs/reasoning/minV1.1/metrics.json) | 200 | 29.50 | 42.34 |
| [midV1.1](outputs/reasoning/midV1.1/metrics.json) | 200 | 35.50 | 44.48 |
| [longV1.1](outputs/reasoning/longV1.1/metrics.json) | 200 | 31.50 | 43.40 |

Two longV1.1 responses had no parseable final answer. Both count towards the 200 questions. To see scores as percentages directly from the saved records, run this additional check for midV1.1.

```sh
python -m scripts.baseline_reasoning --review outputs/reasoning/midV1.1/records.json
```

## 2.3 Preview the original prompts for free

The V1.1 reasoning runs used custom prompts. The built-in `cotV1` prompt differs from these three templates. Run this block in Bash, zsh or PowerShell to copy the exact prompt text from each saved configuration into your local virtual environment.

```sh
python -c "
import json
from pathlib import Path
for version in ('minV1.1', 'midV1.1', 'longV1.1'):
    config = Path('outputs/reasoning') / version / 'config.json'
    prompt = json.loads(config.read_text(encoding='utf-8'))['prompt']
    Path('.venv', version + '.txt').write_bytes(prompt.encode('utf-8'))
"
```

Choose a command below to preview the first question and its prompt. Check that the script selects 200 questions and prints `Preview only`. These commands make no API calls.

```sh
python -m scripts.baseline_reasoning --data data/splits/local_train_hard_200_seed2026.json --limit 200 --model mistral-small-latest --max-tokens 1024 --prompt-file .venv/minV1.1.txt --run-id mistral_reasoning_minV1.1_hard200_run2
python -m scripts.baseline_reasoning --data data/splits/local_train_hard_200_seed2026.json --limit 200 --model mistral-small-latest --max-tokens 1024 --prompt-file .venv/midV1.1.txt --run-id mistral_reasoning_midV1.1_hard200_run2
python -m scripts.baseline_reasoning --data data/splits/local_train_hard_200_seed2026.json --limit 200 --model mistral-small-latest --max-tokens 1024 --prompt-file .venv/longV1.1.txt --run-id mistral_reasoning_longV1.1_hard200_run2
```

## 2.4 Generate new reasoning results with the Mistral API

From the repository root, activate the environment from [Section 2.1](#21-local-setup) and run the first code block in [Section 2.3](#23-preview-the-original-prompts-for-free) to create the three prompt files. You can skip the offline evaluation in Section 2.2.

```sh
python -m pip install openai python-dotenv ujson
```

Add the following line to a local `.env` file in the repository root. Replace the placeholder with your Mistral API key and keep the file out of Git.

```dotenv
MISTRAL_API_KEY=your_api_key_here
```

**Commands with `--execute` send paid requests to Mistral.** Each variant answers the same 200 questions. Allow for 600 requests across all three variants, plus five for the optional test.

### Try five questions first (optional)

```sh
python -m scripts.baseline_reasoning --data data/splits/local_train_hard_200_seed2026.json --limit 5 --model mistral-small-latest --max-tokens 1024 --prompt-file .venv/midV1.1.txt --run-id reasoning_test_5 --execute
```

Check `results/reasoning_test_5/metrics.json` for `"completed": 5`. Use the scores in that file for this test. The full evaluator below counts the other 195 questions as unanswered.

### Generate 200 answers per prompt

Run the command for each variant you want to test. The script writes to `results/<run-id>/` and keeps the saved [V1.1 results](outputs/reasoning/) unchanged.

**minV1.1**

```sh
python -m scripts.baseline_reasoning --data data/splits/local_train_hard_200_seed2026.json --limit 200 --model mistral-small-latest --max-tokens 1024 --prompt-file .venv/minV1.1.txt --run-id mistral_reasoning_minV1.1_hard200_run2 --execute
```

**midV1.1**

```sh
python -m scripts.baseline_reasoning --data data/splits/local_train_hard_200_seed2026.json --limit 200 --model mistral-small-latest --max-tokens 1024 --prompt-file .venv/midV1.1.txt --run-id mistral_reasoning_midV1.1_hard200_run2 --execute
```

**longV1.1**

```sh
python -m scripts.baseline_reasoning --data data/splits/local_train_hard_200_seed2026.json --limit 200 --model mistral-small-latest --max-tokens 1024 --prompt-file .venv/longV1.1.txt --run-id mistral_reasoning_longV1.1_hard200_run2 --execute
```

To **resume** an interrupted run, repeat the same command. The script skips questions already saved in `records.json`. To **start fresh** if you have used `run2` before, replace `run2` with an unused suffix such as `run3` in both the generation command and the evaluation path.

### Evaluate the new predictions

For each variant you ran, check that its `metrics.json` shows `"status": "COMPLETE"` and `"completed": 200`. Then run the matching command below.

```sh
python -X utf8 -m scripts.evaluation results/mistral_reasoning_minV1.1_hard200_run2/predictions.json data/splits/local_train_hard_200_seed2026.json
python -X utf8 -m scripts.evaluation results/mistral_reasoning_midV1.1_hard200_run2/predictions.json data/splits/local_train_hard_200_seed2026.json
python -X utf8 -m scripts.evaluation results/mistral_reasoning_longV1.1_hard200_run2/predictions.json data/splits/local_train_hard_200_seed2026.json
```

Compare `em` and `f1` with [Section 2.2](#22-reproduce-the-saved-scores) after multiplying by 100. Scores can vary when the model behind `mistral-small-latest` changes. Each run also saves its settings in `config.json` and individual responses and scores in `records.json`.

## 2.5 Compare with direct prompting

The direct baseline uses built-in `--prompt-version` values (`minV1`, `midV1`, `longV1`). The example previews the medium prompt with the same questions and token budget. Use a different run ID for each variant. The same paid `--execute` option applies.

```sh
python -m scripts.baseline_mistral_api --list-prompts
python -m scripts.baseline_mistral_api --data data/splits/local_train_hard_200_seed2026.json --limit 200 --model mistral-small-latest --max-tokens 1024 --prompt-version midV1 --run-id direct_midV1.1
```

For other experiments, [baseline_local.py](scripts/baseline_local.py) uses the DeepSeek API (`DEEPSEEK_API_KEY`), and [run_ministral_reasoning.py](scripts/run_ministral_reasoning.py) uses a local CUDA checkpoint. The [data preparation](scripts/prepare_data.py) and [subset sampling](scripts/prepare_hard_subset.py) scripts are optional because this repository already includes the 200 questions.

---

# Part III: Fine-Tuning (`ministral-3-3b-hotpotqa-bf16-90000`)

Use this track to reproduce the closed-book QLoRA fine-tuning experiments that produced the **`ministral-3-3b-hotpotqa-bf16-90000`** checkpoint (alongside `10k` and `30k` training subsets) on HotpotQA.

* **Fine-Tuning Notebook:** `notebooks/Fine_tune_Allin1_final.ipynb`
* **Results Folder:** `Fine-Tuning Results/`

## 3.1 Training Configuration & Artefacts

* **Fine-Tuned Model Checkpoint:** `ministral-3-3b-hotpotqa-bf16-90000` (merged BF16 checkpoint trained on `90,000` HotpotQA pairs).
* **Method & Hyperparameters:** 4-bit QLoRA (`rank = 16`, `alpha = 16` on attention layers), trained with the `midV1` prompt template where loss is computed on answer tokens only (batch size `32`, learning rate `1e-4`, `5` warm-up steps, linear decay).
* **Training Splits & Checkpoints:** Shuffled HotpotQA training set (`seed = 2026`, `447` samples held out for internal validation) split into `10k` (`3` epochs), `30k` (`3` epochs), and `90k` (`5` epochs) runs, with checkpoints saved after every epoch.
* **Stored Outputs:** All checkpoint evaluation logs, metrics, and training summaries are saved inside the `Fine-Tuning Results/` directory (the `90k` epoch 3 checkpoint achieved the peak closed-book Dev score of `20.28%` EM / `29.01%` F1 and is used in System 5 and ablation `6g`).# hotpotqa-rag-reasoning

Multi-hop Open Question Answering and Retrieval-Augmented Generation (RAG) evaluation repository on **HotpotQA** using **Ministral-3-3B-Instruct-2512**, the QLoRA fine-tuned **`ministral-3-3b-hotpotqa-bf16-90000`** checkpoint, and **all-MiniLM-L6-v2** embeddings.

This repository is divided into three distinct experimental tracks:

* **Part I — RAG System & Ablation Evaluations (Kaggle Dual T4 GPUs / Google Colab / Local Notebook):** Full-scale retrieval, context-filtering, and System 6 ablation pipelines (`Systems 1–6` and subtypes `6a–6h`) configured to run on Kaggle (or via Google Colab / `notebook/HotPotQA_Systems_evaluations.ipynb`), write final prediction files to `hotpotqa-rag-reasoning/outputs/`, and score them with the repository evaluation script in `scripts/`.
* **Part II — Prompting & Reasoning Baselines (Local / API):** Controlled scripts for testing prompt ceilings—comparing direct answering against structured chain-of-thought (CoT) reasoning across prompt variants (`minV1`, `midV1`, `longV1`) and local checkpoints.
* **Part III — Closed-Book QLoRA Fine-Tuning:** Notebook and evaluation records for producing **`ministral-3-3b-hotpotqa-bf16-90000`** (alongside `10k` and `30k` variants) on HotpotQA training subsets, with results stored in `Fine-Tuning Results/`.

---

# Part I: RAG System & Ablation Evaluations (Kaggle / Google Colab)

Use this track to run the end-to-end RAG pipelines (`Systems 1–6`) and System 6 one-factor ablations (`6a–6h`), generate final prediction JSON files in the `hotpotqa-rag-reasoning/outputs/` folder, and evaluate Exact Match (EM) and F1 scores. The pipeline is optimised for **Kaggle Notebooks** running on **dual NVIDIA T4 GPUs** (`GPU T4 x2`) so that batches can be processed in parallel across both GPUs.

* **Kaggle Evaluation Notebook (Recommended — Dual T4 Parallel Batching):** [hotpotqa-systems-evaluations](https://www.kaggle.com/code/stallonfernandes/hotpotqa-systems-evaluations)
* **Google Colab Notebook (Single T4 GPU):** [HotPotQA Systems Evaluations (Colab)](https://colab.research.google.com/drive/1MO3PI5yAiYs5wbM0Zh6mNCHNFgTVTfU_?usp=sharing)
* **Local / Repository Notebook:** `notebook/HotPotQA_Systems_evaluations.ipynb`

> **Hardware, Colab & Non-Kaggle Configuration Note:**
> * **Google Colab Setup:** You can also run the evaluations on Google Colab using the linked notebook above—make sure to select a **T4 GPU** runtime (`Runtime > Change runtime type > Hardware accelerator: T4 GPU`). Note that because the pipeline is optimised for Kaggle's **dual T4 GPUs** (`GPU T4 x2`) to process batches in parallel, running on a single T4 GPU in Colab will be slower than on Kaggle.
> * **Local Notebook & Single-GPU Compatibility:** If you prefer not to use Kaggle or Colab, you can run the local notebook located at `notebook/HotPotQA_Systems_evaluations.ipynb`. While execution on a single GPU should work, it has not been extensively tested; if running in a non-Kaggle environment, expect potential path, configuration, or hardware bugs and errors.
> * **Updating `src/config.py`:** By default, `hotpotqa-rag-reasoning/src/config.py` points to Kaggle input paths (`/kaggle/input/datasets/stallonfernandes/...`). If you are **not** running on Kaggle, update `PathConfig` and `VectorDBConfig` in `hotpotqa-rag-reasoning/src/config.py` to point to your local directories instead:
> * `dataset_directory`: switch from `Path("/kaggle/input/datasets/stallonfernandes/hotpot-distractor-datatset")` to `ROOT_DIRECTORY / "dataset"` (or your local HotpotQA directory).
> * `mistral_3_3b_instruct_directory` & `mistral_3_3b_FT_directory`: point to your local base (`Ministral-3-3B-Instruct-2512`) and fine-tuned (`ministral-3-3b-hotpotqa-bf16-90000`) model weight paths (or set the `MISTRAL_MODEL_DIR` environment variable).
> * `kaggle_db_path` / `db_path`: ensure `VectorDBConfig` resolves to your local `ROOT_DIRECTORY / "chroma_db"` directory.
> 
> 
> 
> 

## 1.1 Required Kaggle Dataset Inputs

When running on Kaggle (or using `scripts.initialise_notebook`), the pipeline relies on the following four Kaggle datasets (attach them via **Add Input** if running directly inside a Kaggle Notebook session):

| Input | Purpose | Kaggle Dataset Link |
| --- | --- | --- |
| **Compiled VectorDB** | Pre-built Chroma vector index over the pooled HotpotQA corpus (`483,682` passages) | [stallonfernandes/hotpot-distractor-vector-db](https://www.kaggle.com/datasets/stallonfernandes/hotpot-distractor-vector-db) |
| **Base LLM (`Ministral-3-3B-Instruct-2512`)** | Local base model weights used across Systems 1–4 and 6 | [stallonfernandes/ministral-3-3b-instruct-2512](https://www.kaggle.com/datasets/stallonfernandes/ministral-3-3b-instruct-2512) |
| **Fine-Tuned LLM (`ministral-3-3b-hotpotqa-bf16-90000`)** | Fine-tuned BF16 checkpoint (`90,000` training pairs) used in System 5 and ablation `6g` | [stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000](https://www.kaggle.com/datasets/stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000) |
| **HotpotQA Dataset** | HotpotQA distractor splits (`hotpot_dev_distractor_v1.json` and training files) | [stallonfernandes/hotpot-distractor-datatset](https://www.kaggle.com/datasets/stallonfernandes/hotpot-distractor-datatset) |

## 1.2 Sequence of Commands to Run the Notebook

Once `GPU T4 x2` is selected in Kaggle (or `T4 GPU` in Google Colab, with the four datasets attached if running on Kaggle), execute the notebook cells in the following exact sequence:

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

4. **[STEP 4] Initialise the environment (download LLMs, datasets, and pre-compiled VectorDB) and run the core RAG system evaluations**:
> Running `python -m scripts.initialise_notebook` automatically downloads the required LLM model files, HotpotQA datasets, and the pre-compiled VectorDB from Kaggle. Because it fetches the pre-compiled index directly, **you do not need to run `scripts.download_datasets` or `scripts.build_vector_db**` when using this initialisation script.



```bash
!python -m scripts.initialise_notebook
!python -m scripts.run_pipeline --system 1
!python -m scripts.run_pipeline --system 3
!python -m scripts.run_pipeline --system 4
!python -m scripts.run_pipeline --system 5
!python -m scripts.run_pipeline --system 6

```

*(Note: If you prefer to build or rebuild the dataset and Chroma index manually from scratch instead of using `scripts.initialise_notebook`, run `python -m scripts.download_datasets` followed by `python -m scripts.build_vector_db --rebuild`.)*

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

# Ablation Test 6g (k=3, max similarity, Fine-Tuned ministral-3-3b-hotpotqa-bf16-90000, Direct)
!python -m scripts.run_pipeline --systems 6 --subtype g

# Ablation Test 6h (k=3, max similarity, Base, Chain-of-Thought)
!python -m scripts.run_pipeline --systems 6 --subtype h

```

## 1.3 Prediction Files & Evaluation Script (`scripts/evaluation.py`)

All final prediction files are saved inside `hotpotqa-rag-reasoning/outputs/` (i.e. `outputs/` relative to the repository root, such as `hotpotqa-rag-reasoning/outputs/system_1.json`).

**Please use the evaluation script provided in `scripts/` (`python -m scripts.evaluation`) rather than the original external HotpotQA evaluation script.** The original HotpotQA evaluation script is outdated and incompatible with the latest HotpotQA dataset schema hosted on Hugging Face; `scripts/evaluation.py` has been updated to accept the latest dataset format containing the ground-truth answers and supporting facts.

To score a prediction file from the `hotpotqa-rag-reasoning/` project root against the HotpotQA ground-truth dataset (enabling UTF-8 mode in PowerShell so special characters in Wikipedia titles parse cleanly):

```powershell
$env:PYTHONUTF8=1
python -m scripts.evaluation outputs\system_1.json dataset\hotpot_dev_distractor_v1.json

```

*(On Linux/macOS or inside a Kaggle/Colab terminal, set `export PYTHONUTF8=1` and use forward slashes: `python -m scripts.evaluation outputs/system_1.json dataset/hotpot_dev_distractor_v1.json`.)*

## 1.4 Evaluated RAG Systems & Ablations Reference

| Command Flag | Architecture / Variant | Evidence Source | Dev EM (%) | Dev F1 (%) |
| --- | --- | --- | --- | --- |
| `--system 1` | Closed-book baseline (parametric memory only) | None (`0` passages) | 13.98 | 20.32 |
| `--system 2` | Full supplied-context reader | Supplied (`10` paragraphs) | 45.63 | 59.06 |
| `--system 3` | Single-hop naive RAG (`all-MiniLM-L6-v2` + Chroma) | Pooled corpus (top-`3`) | 20.72 | 27.55 |
| `--system 4` | Multi-hop iterative RAG (up to `2` sequential hops) | Pooled corpus (`<6` passages) | 23.28 | 31.80 |
| `--system 5` | Parallel multi-query CoT RAG (`ministral-3-3b-hotpotqa-bf16-90000`) | Pooled corpus (`<13` passages) | 16.85 | 25.74 |
| `--system 6` | Sentence-level similarity context filter (`k=3`) | Supplied (top-`3` of `10`) | 35.41 | 45.64 |
| `--systems 6 --subtype a–h` | System 6 one-factor ablations (`k`, ranking, weights, CoT) | Supplied (`500` train questions) | — | — |

---

# Part II: Prompting & Reasoning Baselines (Local / API Experiments)

See the [Part II guide](#21-local-setup) above to [reproduce the three V1.1 scores](#22-reproduce-the-saved-scores), [preview the original prompts](#23-preview-the-original-prompts-for-free) or [generate new reasoning results](#24-generate-new-reasoning-results-with-the-mistral-api).

---

# Part III: Fine-Tuning (`ministral-3-3b-hotpotqa-bf16-90000`)

Use this track to reproduce the closed-book QLoRA fine-tuning experiments that produced the **`ministral-3-3b-hotpotqa-bf16-90000`** checkpoint (alongside `10k` and `30k` training subsets) on HotpotQA.

* **Fine-Tuning Notebook:** `notebooks/Fine_tune_Allin1_final.ipynb`
* **Results Folder:** `Fine-Tuning Results/`

## 3.1 Training Configuration & Artefacts

* **Fine-Tuned Model Checkpoint:** `ministral-3-3b-hotpotqa-bf16-90000` (merged BF16 checkpoint trained on `90,000` HotpotQA pairs).
* **Method & Hyperparameters:** 4-bit QLoRA (`rank = 16`, `alpha = 16` on attention layers), trained with the `midV1` prompt template where loss is computed on answer tokens only (batch size `32`, learning rate `1e-4`, `5` warm-up steps, linear decay).
* **Training Splits & Checkpoints:** Shuffled HotpotQA training set (`seed = 2026`, `447` samples held out for internal validation) split into `10k` (`3` epochs), `30k` (`3` epochs), and `90k` (`5` epochs) runs, with checkpoints saved after every epoch.
* **Stored Outputs:** All checkpoint evaluation logs, metrics, and training summaries are saved inside the `Fine-Tuning Results/` directory (the `90k` epoch 3 checkpoint achieved the peak closed-book Dev score of `20.28%` EM / `29.01%` F1 and is used in System 5 and ablation `6g`).
