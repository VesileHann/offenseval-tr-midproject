# OffensEval-TR final talk

[Assignment review and verification](REVIEW.md)

[Presentation preparation guide](PRESENTATION_GUIDE.md)

[Submission PDF](output/Team10_Final.pdf) · [PowerPoint](output/OffensEval-TR.pptx) · [Revised paper](../paper/Team10_Research_Article_Draft_final_typst.pdf)

Present pages 1–14 and stop for questions. Pages 15–26 are the graded appendix.
Use the [December 31 guide](PRESENTATION_GUIDE.md) for the final speaker order,
scripts and handoffs. Reading every line takes about 18–19 minutes. Rehearse a
shorter version to meet the 15-minute limit. The [earlier rehearsal](REHEARSAL.md)
used different scripts and timings.
Reserve three minutes after the talk for questions.

Run `uv run python presentation/check_results.py` from the repository root
to verify the matched baseline, print the main table and check the 36 annotated
BERTurk development errors against the sampled IDs. The command uses the
archived neural results and the official OffensEval-TR ZIP.
Run `uv run python presentation/check_ablations.py` to reproduce the matched
language comparison and paired threshold intervals on slides 10–11.
The PDF uses Libertinus Serif. The editable PowerPoint uses Times New Roman
and carries the page 1–14 speaker notes from [PRESENTATION_GUIDE.md](PRESENTATION_GUIDE.md).
The PDF is the version for submission and presentation.

## Rebuild from the repository root

The SVGs are checked in. To refresh them from the archived JSON summaries,
run `uv run --no-sync --with matplotlib python presentation/charts.py` in
the project environment. The slide text and numerical callouts are maintained
in `main.typ`. The local Data-Ink theme is adapted from SeaSlides.

```bash
typst compile presentation/main.typ presentation/output/Team10_Final.pdf
```

For PowerPoint, use an environment with Typst, typ2pptx and python-pptx.

```bash
python -c 'from typ2pptx.core.converter import convert_typst_to_pptx as convert; convert("presentation/main.typ", "presentation/output/slides.pptx")'
python presentation/export.py
```

The second command sets the font and alignment, adds the page 1–14 speaker notes from
PRESENTATION_GUIDE.md and credits the team.
The intermediate slides.pptx is intentionally excluded from version control.
