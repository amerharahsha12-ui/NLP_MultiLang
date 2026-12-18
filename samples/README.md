# Sample documents (all real)

Downloaded with `python scripts/get_samples.py --per-lang 3`. Each `*.jpg` has a `*.txt` with the
dataset's ground-truth text, used by `scripts/evaluate_ocr.py`. The full OCR experiment
(`experiments/ocr_bench.py`) streams more pages from the same sources.

| Folder | Language | Source | Documents | Licence |
|---|---|---|---|---|
| `ar/` | Arabic | KITAB-Bench (Heakl et al., 2025), reviewed PDF→Markdown subset, [Misraj/KITAB_pdf_to_markdown_reviewed](https://huggingface.co/datasets/Misraj/KITAB_pdf_to_markdown_reviewed) | Real Arabic document pages: ministry / university letters, reports | Apache-2.0 |
| `de/` | German | XFUND (Xu et al., ACL Findings 2022), German subset via [nnul/xfund-multilingual](https://huggingface.co/datasets/nnul/xfund-multilingual) | Real official forms (university, administration) | see the [XFUND repository](https://github.com/doc-analysis/XFUND) |
| `en/` | English | ICDAR 2019 SROIE (Huang et al., 2019), via [jsdnrs/ICDAR2019-SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) | Real scanned receipts / tax invoices | CC BY 4.0 |
