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
| `--prompt-version` | `minV1` (minimal instruction), `midV1` (concise normalised answer rules), or `longV1` (detailed formatting rules) |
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
| `--prompt-version` | `minV1` (minimal instruction), `midV1` (concise normalised answer rules), or `longV1` (detailed formatting rules) |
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

# Part III: Fine-Tuning (`ministral-3-3b-hotpotqa-bf16-90000`)

Use this track to reproduce the closed-book QLoRA fine-tuning experiments that produced the **`ministral-3-3b-hotpotqa-bf16-90000`** checkpoint (alongside `10k` and `30k` training subsets) on HotpotQA.

* **Fine-Tuning Notebook:** `notebooks/Fine_tune_Allin1_final.ipynb`
* **Results Folder:** `Fine-Tuning Results/`

## 3.1 Training Configuration & Artefacts

* **Fine-Tuned Model Checkpoint:** `ministral-3-3b-hotpotqa-bf16-90000` (merged BF16 checkpoint trained on `90,000` HotpotQA pairs).
* **Method & Hyperparameters:** 4-bit QLoRA (`rank = 16`, `alpha = 16` on attention layers), trained with the `midV1` prompt template where loss is computed on answer tokens only (batch size `32`, learning rate `1e-4`, `5` warm-up steps, linear decay).
* **Training Splits & Checkpoints:** Shuffled HotpotQA training set (`seed = 2026`, `447` samples held out for internal validation) split into `10k` (`3` epochs), `30k` (`3` epochs), and `90k` (`5` epochs) runs, with checkpoints saved after every epoch.
* **Stored Outputs:** All checkpoint evaluation logs, metrics, and training summaries are saved inside the `Fine-Tuning Results/` directory (the `90k` epoch 3 checkpoint achieved the peak closed-book Dev score of `20.28%` EM / `29.01%` F1 and is used in System 5 and ablation `6g`).