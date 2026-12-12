# Vridhi Components | Invoice reconciliation

Run from the repository root. Tested with Python 3.13 and MCP 2.3.0.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m app.run --input cases.jsonl --output out/
make eval
python -m unittest eval.test_runtime
```

The sample SQLite database and 40 UTF-8 scans are included. `make seed` regenerates the bundled data, including 625 rows across six tables. It writes only to data/demo.db and data/docs. No seeding is needed for external data.

## Use an OpenAI-compatible provider

```sh
export DATA_DB="$PWD/data/demo.db"
export DOCS_DIR="$PWD/data/docs"
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="qwen2.5:3b"
# Set LLM_API_KEY in your shell for providers requiring authentication.
python -m app.run --input cases.jsonl --output out/
```

Set the base URL to the API root including any /v1 prefix. The client appends /chat/completions. For a remote service, the configured provider will receive invoice data and vendor information. Use an approved endpoint. Without LLM_MODEL the deterministic demo uses catalog capability labels and a narrow parser for the sample pipe-delimited OCR layout. Use model mode for varied layouts. Provider errors cause abstention.

Use a unique filename-safe case_id for each line. Example input follows.

```json
{"case_id":"sample","input":{"text":"Reconcile INV-003"}}
```

Read out/results.jsonl and out/traces/sample.jsonl. Answered cases contain all six decision fields. Other cases use final_answer.reason or final_answer.question. Trace files include case data and should be kept private.

## Execution

The CLI starts three stdio subprocesses using the same Python interpreter. To inspect one individually, run python -m app.server followed by invoice_store, erp_db or ap_rules. Each server exposes its own tool catalog. SQL uses read-only connections and bound values. The rule server checks duplicate registrations in the same SQLite file.

The orchestrator resolves the requested invoice against the register, plans goals and delegates through JSON packets. The agents share case-local notes. In model mode each role selects a batch of tool names from advertised descriptions and argument names. Python binds evidence to arguments, enforces role scope and required evidence, and expands receipt lookups over GRNs. The extractor interprets the scan, the matcher aligns normalized items and PO lines and pools receipts, and compliance requests GSTIN validation, line settlement and the final decision. A typical complete case uses five model requests for the bundled layout and six for model extraction with a hard limit of ten. MCP calls retry once. No agent may supply its own payment total.

## Interpretation and limitations

- GSTIN validation checks structure, state prefix and checksum offline. It cannot establish live registration. Supplier state comes from the vendor master. E04 reports the charged type and retains the printed combined percentage.
- Missing PO implies no linked receipt and E03. A missing PO reference in the scan instead requires abstention. With no GRN, E02 is skipped. A missing item in existing receipts counts as zero received.
- Duplicate status considers every other registration with the same vendor, number and FY. Holds leave the line match classification intact. Amounts use decimal arithmetic with half-up rounding at invoice level.
- A line with conflicting item and PO evidence causes abstention. Item normalization ignores punctuation and case. Repeated items consume received units in invoice order. The parser relies on the model for noisy line transcription. It does not perform image OCR.
- The shipped data is synthetic and uses a common layout. The offline score measures those fixtures only. The provider contract test mocks chat completions and runs real stdio servers.

## Evaluation

make eval pins the sample database and documents and respects LLM_MODEL. Unset LLM_MODEL to reproduce the offline baseline. eval/expected.json holds the requests and expected decisions. eval/score.py generates eval/cases.jsonl and compares exact status, decision fields, note length, agent sets, tool sets and cited ID sets. For unclear or unavailable cases it checks the status and presence of a question or reason. eval/results.json contains per-case checks, fractions for each accuracy metric and the count of correct abstentions. The separate runtime tests exercise provider parsing and retry behavior.
