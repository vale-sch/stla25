# STLA25 — Genesis Table-QA Dataset

Companion artifacts for the KI 2026 paper **"Code Generation for Open Data Statistics: Case Study on the Genesis Database"** (Schmidberger, Lapp, Melan, Maucher).

This repository releases the synthetic training data, the unified hierarchical JSON blueprints, and the transformation notebook used to convert XLSX/CSV files from the German Federal Statistical Office (Genesis Online) into a unified JSON schema for fine-tuning LLMs on code-based Table-QA.

## Contents

| Path                                                                      | Description                                                                                                                                                                            |
| ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `unified_hierarchical_blueprints_training/`                               | 3,368 JSON files: deterministic linearizations of Genesis tables. Files ending in `_de_flat.json` are derived from CSV; the others from XLSX.                                          |
| `final_training_dataset_combined_csv_xlsx_with_negative_train.jsonl`      | 14,185 question–code training pairs (incl. negative cases).                                                                                                                            |
| `final_training_dataset_combined_csv_xlsx_with_negative_validation.jsonl` | 1,686 validation pairs.                                                                                                                                                                |
| `create_new_json_out_of_both.ipynb`                                       | Notebook combining XLSX- and CSV-derived JSON blueprints into the unified hierarchical schema.                                                                                         |
| `finetune.py`                                                             | LoRA fine-tuning script (HuggingFace `transformers` + `peft`). Reproduces the training configuration reported in the paper.                                                            |
| `eval_model.ipynb`                                                        | Evaluation notebook: runs a fine-tuned model on the 252-item test set, executes the generated Python, and computes the Functional Success Score per complexity level and input format. |

## Dataset Schema

Each line in the `.jsonl` files is one training example:

```json
{
  "table_id": "61262-0003.json",
  "title": ["...", "..."],
  "json_blueprint": { "top_header_structure": {...}, "left_header_summary": {...}, "example_access_paths": [...] },
  "question": "...",
  "code": "..."
}
```

- `table_id` — Genesis table identifier, links to the corresponding file in `unified_hierarchical_blueprints_training/`.
- `json_blueprint` — structural context passed to the LLM at training and inference time (headers, sample keys, example access paths). No raw values.
- `question` — natural language question.
- `code` — executable Python that retrieves the answer from the full JSON via `data[...]` accesses and prints the result.

## Intended Use

- Fine-tune open-source LLMs (LoRA) for code generation on hierarchical statistical tables.
- Reproduce the evaluation in the paper.
- Train or benchmark new Table-QA approaches on Genesis-style multi-header data.

## Usage

1. Place the `.jsonl` training/validation files under `./datasets/` (or adjust `base_path` in `finetune.py`).
2. Run `python finetune.py` to fine-tune the configured base model with LoRA. Adapters are merged and the resulting model is saved under `./models/`.
3. Open `eval_model.ipynb`, set `ground_path` to the model directory, and execute the cells to reproduce the Functional Success Score.

Hardcoded paths in the scripts (`./datasets/`, `./models/`, `./evaluation`) are placeholders — adjust to your environment.

## Fine-Tuning Configuration

Reported results use the following LoRA setup (see paper, Sec. 3.3):

- `rank = 32`, `alpha = 64`
- `batch_size = 1`, `gradient_accumulation_steps = 32`
- `learning_rate = 3e-5`
- max 5 epochs, early stopping at epoch 2
- single NVIDIA RTX 6000 Pro (Blackwell)

## Citation

```bibtex
@inproceedings{schmidberger2026genesis,
  title     = {Code Generation for Open Data Statistics: Case Study on the Genesis Database},
  author    = {Schmidberger Valentin and Lapp Julia and Melan Albrecht and Maucher Johannes},
  booktitle = {KI 2026: Advances in Artificial Intelligence},
  year      = {2026}
}
```

## License

Source tables originate from the German Federal Statistical Office (Destatis) Genesis Online portal and are subject to the Destatis Data Licence Germany – Attribution – Version 2.0 (DL-DE→BY-2.0). Derived JSON blueprints and synthetic question–code pairs in this repository are released under the same terms for non-commercial research use. Please cite the paper and Destatis when reusing.

## Contact

Valentin Schmidberger — `schmidberger@hdm-stuttgart.de`
