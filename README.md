# FIRE: Learning to Navigate and Act on Real-World Files via Stateful Reinforcement Learning

FIRE studies **File Reasoning**: instead of receiving text or Markdown extracted in advance, an agent must inspect and operate on native XLSX, PDF, DOCX, and PPTX files with executable tools. The agent works inside a persistent sandbox, so files created or modified in one interaction remain available in subsequent interactions. This makes file exploration, program execution, error recovery, and long-horizon planning part of the reasoning problem.

This repository provides the public benchmark subset and code for collecting documents, converting file formats, generating questions, running models with persistent file tools, and evaluating answers.

## Release scope

The benchmark described in the paper contains **410 questions**. This repository releases **242 questions** whose source files can either be included directly or retrieved from a clear public source. The remaining questions are omitted from the public release because the redistribution rights, provenance, or privacy status of their source files could not be verified with sufficient confidence.

## Repository contents

| Path | Description |
| --- | --- |
| [`TASKS.csv`](TASKS.csv) | Public benchmark manifest containing 242 tasks |
| [`files/`](files/) | 50 bundled Wikipedia-derived XLSX files |
| [`WIKIPEDIA_ATTRIBUTION.csv`](WIKIPEDIA_ATTRIBUTION.csv) | Source, license, and modification information for the bundled spreadsheets |
| [`get_docx_common.py`](get_docx_common.py) | Document collection from Common Crawl |
| [`to_pdf.py`](to_pdf.py) | Office-document-to-PDF conversion |
| [`tabular_to_json.py`](tabular_to_json.py) | CSV/XLSX-to-JSON conversion |
| [`generate_question_vlm.py`](generate_question_vlm.py) | Question generation from PDFs with a vision-language model |
| [`generate_question_from_json_excel.py`](generate_question_from_json_excel.py) | Question generation from structured table data |
| [`try_one.py`](try_one.py) | Single-task inference demo |
| [`infer_and_judge.py`](infer_and_judge.py) | Batch inference and LLM-based evaluation |
| [`api_config.yaml`](api_config.yaml) | Inference-model configuration examples |

## Dataset format

Each row in `TASKS.csv` contains four fields:

| Field | Description |
| --- | --- |
| `file_name` | Expected name of the source file |
| `url` | An HTTP(S) source URL or a repository-relative path such as `files/item97.xlsx` |
| `question` | Question to answer using the source file |
| `golden_answer` | Reference answer |

The file is UTF-8 encoded. A minimal loader is:

```python
import csv

with open("TASKS.csv", encoding="utf-8-sig", newline="") as f:
    tasks = list(csv.DictReader(f))

print(len(tasks))             # 242
print(tasks[0]["question"])
```

For a repository-relative `url`, use the file already stored in this repository. For an HTTP(S) `url`, download the file from the original provider and retain the name given by `file_name` when running the evaluation harness. External links may change after release.

## Installation

The evaluation code requires Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
cp .env.example .env
```

Add only the API credentials and endpoints that you intend to use to `.env`. Do not commit that file.

LibreOffice is needed only for converting DOC, DOCX, PPT, or PPTX files to PDF. On Ubuntu or Debian:

```bash
sudo apt-get update
sudo apt-get install -y libreoffice
```

## Quick start

The following example runs one released task using the bundled `item97.xlsx` file:

```bash
export DEEPSEEK_API_KEY="your-api-key"

python3 try_one.py \
  --model deepseek-reasoner \
  --file files/item97.xlsx \
  --question "Among players who are 6-10 tall, which college or colleges appear most frequently? If multiple colleges tie, list all tied colleges in ascending lexicographic order, separated by a comma."
```

The reference answer for this task is available in `TASKS.csv`. Use `--save-trace output.json` to save the complete model and tool trajectory.

Model endpoints used by the inference harness are configured in `api_config.yaml`. The provided DeepSeek and OpenAI entries read credentials from environment variables; additional OpenAI-compatible, Azure OpenAI, or local vLLM endpoints can be added using the examples in that file.

## Batch inference and evaluation

The batch harness accepts JSON or JSONL records. Each record should contain a formatted question, a reference answer, and a local path to the corresponding source file:

```json
{
  "task_id": "item97",
  "formatted_question": "Among players who are 6-10 tall, which college or colleges appear most frequently? If multiple colleges tie, list all tied colleges in ascending lexicographic order, separated by a comma.\n\nHere is the file:\nitem97.xlsx",
  "answer": "Duke, Kentucky",
  "prewrites": [
    {
      "filename": "item97.xlsx",
      "fpath": "files/item97.xlsx",
      "binary": true
    }
  ]
}
```

Run inference followed by LLM-based judging with:

```bash
python3 infer_and_judge.py \
  --input benchmark.jsonl \
  --output_dir outputs \
  --model deepseek-reasoner \
  --judge_model deepseek-chat \
  --max_iterations 15
```

Useful options include:

- `--no_tools`: disable Python and shell tool calls.
- `--no_files`: withhold task files and disable tool use for a text-only ablation.
- `--avg_of_n N`: run each task `N` times and save each run separately.
- `--skip_infer --inference_jsonl PATH`: judge an existing inference file.
- `--skip_judge`: run inference without answer evaluation.

Use `python3 infer_and_judge.py --help` for the complete command-line interface.

### Paper evaluation protocol

The paper evaluates every model in the same stateful sandbox with a maximum of 15 interaction rounds, reports the average over three independent runs, and uses GPT-5-mini as the final-answer judge. With the corresponding API entries configured, the relevant harness settings are:

```bash
python3 infer_and_judge.py \
  --input benchmark.jsonl \
  --output_dir outputs \
  --model <configured-model> \
  --judge_model gpt5-mini \
  --max_iterations 15 \
  --avg_of_n 3
```

## Data construction utilities

These scripts cover document collection, file conversion, and question generation. They are not required to use the released tasks.

### Collect documents from Common Crawl

```bash
python3 get_docx_common.py \
  --crawl CC-MAIN-2025-33 \
  --types docx,pptx \
  --target 2000 \
  --out raw_documents
```

### Convert Office documents to PDF

```bash
python3 to_pdf.py \
  --input_path raw_documents \
  --output_path pdf_documents \
  --filter-english \
  --max-pages 19
```

### Convert tables to JSON

```bash
python3 tabular_to_json.py \
  --input_path raw_tables \
  --output_path table_json
```

### Generate candidate questions

From PDFs:

```bash
python3 generate_question_vlm.py \
  --in-dir pdf_documents \
  --out questions_pdf.jsonl \
  --model gemini-2.5-pro \
  --judge-model gemini-2.5-pro \
  --per-file 5 \
  --parallel \
  --max-workers 4
```

From structured table JSON:

```bash
python3 generate_question_from_json_excel.py \
  --in-dir table_json \
  --out questions_tables.jsonl \
  --model gpt5 \
  --judge-model gpt4o \
  --per-file 2 \
  --parallel \
  --max-workers 4
```

Question-generation models and endpoints are configured through `.env` and the model registry in `api.py`.

## Data provenance and redistribution

The bundled spreadsheets are derived from Wikipedia tables through the WikiSQL snapshot and were modified during benchmark construction, including cell merging and, for some files, row removal. Per-file attribution and modification notes are provided in `WIKIPEDIA_ATTRIBUTION.csv`. The underlying Wikipedia table content is identified there as CC BY-SA 4.0.

Files referenced by HTTP(S) URLs remain hosted by their original providers and are downloaded directly from the URLs in `TASKS.csv`.

## Security

The inference harness executes model-generated Python and shell commands as local subprocesses in per-task temporary directories. Run it in an appropriately isolated environment. Execution timeouts can be configured with `FIRE_SANDBOX_CODE_TIMEOUT` and `FIRE_SANDBOX_SHELL_TIMEOUT`.

## Citation

```bibtex
@inproceedings{ma2026fire,
  title     = {{FIRE}: Learning to Navigate and Act on Real-World Files via Stateful Reinforcement Learning},
  author    = {Ma, Jingyuan and Li, Zheng and Li, Rui and Song, Siyao and Zeng, Ying and Li, Minghao and Sui, Zhifang},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026}
}
```
