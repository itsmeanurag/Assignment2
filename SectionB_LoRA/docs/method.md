# GST invoice header extraction

## Project layout

- [predict.py](predict.py) runs inference. [adapter/](adapter/) contains the trained LoRA weights and configuration.
- [section_b/](section_b/) contains the standalone LoRA layer and its tests. [answers.md](answers.md) shows the calculations for Q1–Q4.
- [data/](data/) contains the three JSONL splits and [manual review records](data/review/).
- [scripts/](scripts/) contains the dataset generator, training loop and report builder.
- [results/predictions/](results/predictions/) contains raw replies and parsed predictions. [results/training/](results/training/) contains the loss curve and logs. [analysis.json](results/analysis.json) stores the error explanations.
- [docs/](docs/) contains the README source, adapter URL and training environment snapshot.

Run all commands from the project root. For inference alone, install the dependencies and run the adapter prediction command below. To regenerate the dataset, run `python -m scripts.generate`. This overwrites all three splits. Training replaces the local adapter and loss files.

Edit [docs/method.md](docs/method.md) to change the introduction or instructions. Running `python -m scripts.report` rebuilds this README from that template and the saved results.

## Data and review
Python templates with seed 173 generate 1,500 train, 200 validation and 200 test records. The generator samples fictional vendors from separate pools, creates synthetic GSTINs with check digits, varies date and currency formats, mixes English and Hindi, shuffles header lines and adds simulated OCR mistakes in labels. Each target is omitted independently with probability 0.16. When omitted, its label is null. The buyer GSTIN, PO date and taxable amount are distractors. The generator checks uniqueness and 80–200 whitespace-separated words. The same templates occur across splits, so these scores may overestimate performance on new layouts or scans with damaged values.

The notebook samples 100 training rows with seed 77. The reviewer compares each field against the scan and records approvals or corrected labels in data/review/review.json. Regeneration overwrites corrections. Use the supplied data files for exact reproduction.

## Experiment
Run on a T4 with Python and the dependencies below. The unmodified Qwen3.5-2B text model runs first. One epoch of LoRA uses rank 8, alpha 16, no dropout, AdamW at 0.0001, effective batch 8 (last batch smaller), FP16 autocast and FP32 adapter parameters. Targets are q, k, v, o, gate, up and down projections where present. Padding and prompt tokens are excluded from loss. Validation measures answer loss after training. Both test runs use the same prompt, greedy decoding, thinking disabled and up to 160 new tokens.

```bash
pip install -r requirements.txt
python -m section_b.test_scratch
python predict.py --model-dir Qwen/Qwen3.5-2B --input data/test.jsonl --output results/predictions/base.jsonl --raw results/predictions/base.raw
python -m scripts.train
python predict.py --model-dir adapter --input data/test.jsonl --output results/predictions/preds.jsonl --raw results/predictions/tuned.raw
python -m scripts.report
```

Replace adapter with a Hugging Face adapter repo ID for remote inference. Input requires id and input only. Valid JSON means a raw object with exactly the six keys, correct types, enum labels and ISO dates or nulls. Invalid replies produce an all-null fallback in predictions and fail exact match. Metrics use raw replies. Micro field F1 = 2TP/(2TP+FP+FN) over non-null key-value pairs. A wrong non-null value adds both FP and FN. Invalid replies miss every present target. Exact match requires equality of all six values, including nulls.
