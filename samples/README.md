# Sample documents

Downloaded with `python scripts/get_samples.py --per-lang 3`. Each `*.jpg` has a `*.txt`
holding the dataset's ground-truth text, which `scripts/evaluate_ocr.py` compares with the OCR output.

| Folder | Language | Source | Document type | Licence |
|---|---|---|---|---|
| `en/` | English | ICDAR 2019 SROIE (Huang et al., ICDAR 2019), via [jsdnrs/ICDAR2019-SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) | Scanned receipts / tax invoices | CC BY 4.0 |
| `de/` | German | XFUND (Xu et al., *XFUND: A Benchmark Dataset for Multilingual Visually Rich Form Understanding*, ACL Findings 2022), German subset via [nnul/xfund-multilingual](https://huggingface.co/datasets/nnul/xfund-multilingual) | Real official forms (university, administration) | See the [original XFUND repository](https://github.com/doc-analysis/XFUND) |
| `ar/` | Arabic | [KhalfounMehdi/arabic-latin-invoices-synthetic](https://huggingface.co/datasets/KhalfounMehdi/arabic-latin-invoices-synthetic) | Synthetic Arabic tax invoices with ground truth | CC BY 4.0 |

Why synthetic for Arabic: there is no widely used public benchmark of real scanned Arabic
invoices or official forms. The synthetic set has realistic layouts, Arabic-Indic digits and
scan degradation, plus exact ground truth, which makes the OCR measurable.
