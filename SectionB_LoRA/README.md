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


Manual review covered 100 training records. Corrections affected 0 records. none

## Results

|Model|Valid JSON (schema)|Field F1|Exact match|
|---|---:|---:|---:|
|base|47.00%|55.57%|12.50%|
|tuned|100.00%|100.00%|100.00%|

Validation loss after training = 0.0003264510844746837

![Training loss](results/training/loss.png)

## Error analysis

### base / test-0000

भुगतान का तरीका  UPI  ||  कार्यालय प्रति | Duplicatc for Transporter  ||  PO Date: 01/05/2025  |  Taxable value INR 366,593.15  ||  Ref No. MY/24205   Dispatch from Mysuru Industrial Area, Block 23  ||  आपूर्तिकर्ता - BluePeak & Sons  ||  ग्राहक / Bill To: Anand Depot | Buyer GSTIN: 07MZDPO8821J1ZP  ||  Grand Total : INR 432,579.92  ||  Seller GSTlN : 29LSWPX3449O1ZY  ||  Terms agreed in the original purchase order apply to this consignment.  ||  The recipient should verify the description against the purchase order before unloading.  ||  Packing details are provided on the reverse side of the transport copy.  ||  Please retain this copy for your records and confirm receipt by return mail.  ||  Goods once dispatched travel at the risk of the consignee unless otherwise agreed.  ||  Please quote the reference number in all correspondence with our accounts department.  ||  यह दस्तावेज़ कंप्यूटर द्वारा जारी किया गया है और हस्ताक्षर आवश्यक नहीं हैं।  ||  Any shortage in quantity must be reported within two working days of receipt.

Differences (expected, predicted) or invalid reply

```json
{
  "doc_type": [
    null,
    "delivery_challan"
  ],
  "invoice_date": [
    null,
    "2025-05-01"
  ]
}
```

none

### base / test-0001

lnvoice Date | 05/03/2024
Payment mode  NEFT
ग्राहक / Bill To: Orchid Retail | Buyer GSTIN: 07YSYPP3597C1ZD
विक्रेता GSTIN : 07EADPI3575X1ZP
मूल प्रति / Orlginal for Recipient
Seller | Aditi & Sons
Ref No. DE/45602   Dispatch from Delhi Industrial Area, Block 17
CREDIT NOTE
PO Date: 22/02/2024  |  Taxable value INR 28,063.50
Terms agreed in the original purchase order apply to this consignment.
For enquiries about dispatch contact the warehouse manager during normal office hours.
कृपया भुगतान करते समय संबंधित दस्तावेज़ का क्रमांक अवश्य लिखें।
Goods once dispatched travel at the risk of the consignee unless otherwise agreed.

Differences (expected, predicted) or invalid reply

```json
{
  "invoice_date": [
    "2024-03-05",
    "2024-02-22"
  ],
  "total_inr": [
    null,
    28063.5
  ]
}
```

verifed

### base / test-0002

भुगतान माध्यम | CREDIT / उधार
ग्राहक / Bill To: Anand Depot | Buyer GSTIN: 07EZUPS5886Y1Z7
Ref No. CH/75767   Dispatch from Chennai Industrial Area, Block 12
PO Date: 13/08/2024  |  Taxable value INR 5,34,600.08
GSTIN of supplier  33BNXPR6123V1ZR
मूल प्रति / Orlginal for Recipient
TAX INVOICE / कर चालान
Supplier  Nitya Steel Works
बिल दिनांक - 25/08/2024
Goods once dispatched travel at the risk of the consignee unless otherwise agreed.
सभी विवाद स्थानीय न्यायालय के अधिकार क्षेत्र के अधीन होंगे।
माल प्राप्त करने से पहले पैकेट की संख्या और स्थिति की जाँच करें।

Differences (expected, predicted) or invalid reply

```json
{
  "total_inr": [
    null,
    534600.08
  ]
}
```

verified

### base / test-0003

PO Date: 09/10/2024  |  Taxable value INR 519,397.61  ||  जारी तिथि  2024-10-21  ||  ग्राहक / Bill To: Anand Depot | Buyer GSTIN: 07TUQPS8287R1ZJ  ||  DEBIT NOTE / डेबिट नोट  ||  Seller GSTlN : 33HVKPN1095Y1ZB  ||  Ref No. CH/19672   Dispatch from Chennai Industrial Area, Block 7  ||  प्राप्तकर्ता प्रति  Page 0l of 02  ||  Payment mode | CASH  ||  Packing details are provided on the reverse side of the transport copy.  ||  For enquiries about dispatch contact the warehouse manager during normal office hours.  ||  Any shortage in quantity must be reported within two working days of receipt.  ||  सभी विवाद स्थानीय न्यायालय के अधिकार क्षेत्र के अधीन होंगे।  ||  माल प्राप्त करने से पहले पैकेट की संख्या और स्थिति की जाँच करें।  ||  Please quote the reference number in all correspondence with our accounts department.  ||  Terms agreed in the original purchase order apply to this consignment.  ||  Goods once dispatched travel at the risk of the consignee unless otherwise agreed.  ||  सामान की वापसी के लिए मूल प्रति साथ लाना अनिवार्य है।

Differences (expected, predicted) or invalid reply

```json
{
  "vendor_name": [
    null,
    "Chennai Industrial Area, Block 7"
  ],
  "total_inr": [
    null,
    519397.61
  ]
}
```

verified

### base / test-0004

प्राप्तकर्ता प्रति  Page 0l of 02
Ref No. PU/17815   Dispatch from Pune Industrial Area, Block 38
Seller GSTlN : 27JAMPD9233Z1ZB
PO Date: 19/10/2023  |  Taxable value INR 4,96,320.94
Sold by | Ganga Industrial Supplies
ग्राहक / Bill To: Orchid Retail | Buyer GSTIN: 07EODPR1815P1ZG
lnvoice Date : 31 Oct 2023
कुल राशि  Rs. 585,658.72
Terms agreed in the original purchase order apply to this consignment.
Goods once dispatched travel at the risk of the consignee unless otherwise agreed.
माल प्राप्त करने से पहले पैकेट की संख्या और स्थिति की जाँच करें।

Differences (expected, predicted) or invalid reply

```json
{
  "doc_type": [
    null,
    "bill_of_supply"
  ]
}
```

verified

## Adapter

https://huggingface.co/Anurag1107/LoRA_Qwen
