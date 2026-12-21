# RAG Project: Failures, Fixes, and Evaluation Notes

## 1. Reported issues and what helped

### Text extraction from image-heavy PDFs

Some PDFs contained pages where important text was embedded in images. The
current PDF text-loading path could not reliably extract that content, so
retrieved chunks were incomplete or missing. This is an extraction problem
before retrieval: embeddings cannot find text that was never extracted.

**Remediation:** add OCR or a vision-capable document extraction step for
image-only pages, preserve each page's source metadata, and inspect extracted
text from representative scanned pages before ingestion. The current ingestion
script uses `PyPDFDirectoryLoader`; an OCR fallback is not shown in that
script.

### Exact numeric retrieval

Dense semantic search can rank conceptually similar text above a chunk
containing the exact number, identifier, or wording. This was noticeable for
questions whose answer depended on a particular numeric value.

**Reported remediation:** combine lexical BM25-style search with dense vector
search and use Reciprocal Rank Fusion (RRF) to combine their rankings. Lexical
matching helps preserve exact terms and numbers, while dense retrieval helps
with paraphrases. Verify this path with numeric queries and inspect the
expected document/page rank; the current vector-store configuration includes a
PostgreSQL text-search column and RRF.

## 2. Recorded evaluation outcome

The recorded run contains 13 questions. Hit@5 was **1.00** and MRR@5 was
approximately **0.91**: every expected PDF/page appeared in the top five, but
not every match ranked first. Mean correctness and faithfulness judge scores
were both **1.00**, with no questions marked failed at the 0.7 threshold.

These are encouraging results, not proof of perfect quality. A single LLM
judge can be overly generous, and this dataset has few deliberately difficult
or negative examples. Review lower-ranked retrievals and calibrate the judge
with known incorrect and unsupported answers.