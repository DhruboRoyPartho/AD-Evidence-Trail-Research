# Academic Report — Build Notes

This folder contains the complete, submission-ready research project report for
**ICE4252 — Research Project**, built directly from the `ad-evidence-trail2`
codebase and its final, seven-round-audited evaluation results (`results/final/`).

## Files

| File | Description |
|---|---|
| `report.docx` | **The primary deliverable.** Full formatted report — cover page, certificate, approval page, declaration, acknowledgement, abstract, table of contents, all 6 chapters, references, appendices. A4 page size, Times New Roman body text, 1.5 line spacing, page numbers in the footer, 1.5" left margin for binding. |
| `report.md` | Markdown source of the same content — the single source of truth; `report.docx` and `report.tex` are both generated from it. |
| `report.tex` | LaTeX rendering of the same content, generated via Pandoc. **Not compiled or verified** — this environment has no LaTeX distribution installed, so no `pdflatex`/`xelatex` run was possible. Compile it yourself (e.g. `pdflatex report.tex`, run twice for the TOC) if you need a LaTeX-built PDF. |
| `references.bib` | BibTeX source for every citation in the report — all real, verifiable sources (PrimeKG, DALK, RAG, sentence-transformers, NetworkX, scikit-learn, OASIS, Ollama, MedGemma, matplotlib, pandas). No fabricated citations. |
| `figures/` | All 9 figures at 300 dpi PNG + vector SVG: 6 original diagrams (system architecture, graph-construction pipeline, retrieval flowchart, verification flowchart, module-interaction diagram, evaluation workflow) generated from scratch with `source/make_diagrams.py`, plus 3 real result figures copied directly from `results/final/figures/`. |
| `tables/` | `raw_metrics_n50.csv` (the actual per-patient evaluation data every table in Chapter 5 is computed from) and `metrics_summary.md` (the pipeline's own aggregated output). |
| `source/*.md` | The report broken into per-chapter Markdown source files, concatenated (in this order) to produce `report.md`. |
| `source/make_diagrams.py` | Regenerates every diagram in `figures/` from scratch (`python academic_report/source/make_diagrams.py`). |
| `assets/` | University logo goes here — **see `assets/README.md`, this is the one incomplete piece** (a pasted chat image can't be extracted to disk by the available tools; needs you to save the file or authorize fetching the official one). |

## Regenerating `report.docx` after an edit

Edit the relevant `source/NN_*.md` file, then:

```bash
cd academic_report
cat source/00_frontmatter.md source/01_chapter1.md source/02_chapter2.md \
    source/03_chapter3.md source/04_chapter4.md source/05_chapter5.md \
    source/06_chapter6_refs_appendix.md > report.md
# (keep a blank line between each file — see note below)
sed -i 's#\.\./figures/#figures/#g' report.md
pandoc report.md --reference-doc=reference.docx --toc --toc-depth=3 --resource-path=.:figures -o report.docx
```

**Concatenation note:** each `source/*.md` file must be joined with a *blank line* between them, not just a newline — Pandoc's Markdown reader needs a blank line before a heading or it gets merged into the previous paragraph as literal text (this bug was caught and fixed during this build; use `printf "\n\n"` between files, not a plain `cat`, if you script this yourself).

## Known limitations of this deliverable

1. **No PDF was produced.** This build environment has no LibreOffice, no `wkhtmltopdf`/`weasyprint`, and no LaTeX distribution — all standard ways to generate a PDF from a docx/markdown source were unavailable. Open `report.docx` in Word or LibreOffice and use *File → Save As → PDF* (or *Export as PDF*) to get one; it will take under a minute.
2. **The university logo is a placeholder** (see `assets/README.md`) — this is the only front-matter element not fully complete.
3. **List of Figures / List of Tables** are written as plain Markdown lists rather than a live Word field (`TC`/`SEQ` fields with auto page numbers). They are complete and accurate but do not have page numbers; if you want live page numbers, use Word's *References → Insert Table of Figures* after inserting captions via *Insert Caption* on each figure/table.
4. **Signature lines on the Certificate and Approval Page are intentionally blank** — they are meant to be signed physically/digitally by the supervisor and department head; this is standard for a thesis template and not an omission.

## Reproducibility

Every number in Chapter 5 is generated directly by the underlying research codebase, not hand-entered:

```bash
python -m src.run_final                 # regenerates results/final/ (n=50, ~2-3 hours, needs Ollama + medgemma:4b)
pytest tests/ -m "not slow" -v           # 376 fast tests, ~15 seconds, no LLM required
```

See `docs/VERIFICATION_REPORT.md` in the project root for the complete seven-round independent audit history referenced throughout Chapter 5.
