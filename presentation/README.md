# OffensEval-TR final talk

[PDF](output/slides.pdf) · [PowerPoint with speaker notes](output/OffensEval-TR.pptx) · [Revised paper](../paper/Team10_Research_Article_Draft_final_typst.pdf)

The 12-slide English talk covers the pre-specified test comparison, exploratory
models, development learning curve and matched Gemma-2-9B experiment.
The PDF uses Libertinus Serif. The editable PowerPoint uses Times New Roman
for portability. The figures are embedded vector graphics.

## Rebuild from the repository root

The SVGs are checked in. To refresh them from the archived JSON summaries,
run `uv run --no-sync --with matplotlib python presentation/charts.py` in
the project environment. The slide text and numerical callouts are maintained
in `main.typ`. The local Data-Ink theme is adapted from SeaSlides.

```bash
typst compile presentation/main.typ presentation/output/slides.pdf
```

For PowerPoint, use an environment with Typst, typ2pptx and python-pptx.

```bash
python -c 'from typ2pptx.core.converter import convert_typst_to_pptx as convert; convert("presentation/main.typ", "presentation/output/slides.pptx")'
python presentation/export.py
```

The second command adjusts font and text alignment in the exported slides.
The intermediate slides.pptx is intentionally excluded from version control.
