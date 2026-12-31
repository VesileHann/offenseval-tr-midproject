"""Prepare a public copy of the Team 10 deck from the Typst conversion."""
import re
from datetime import datetime, timezone
from pathlib import Path

from pptx import Presentation
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT


def load_speaker_notes():
    text = (Path(__file__).parent / "PRESENTATION_GUIDE.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^## Page (\d+)\b(.*?)(?=^## Page \d+\b|\Z)", text, re.M | re.S)
    notes = {}
    for page, block in blocks:
        match = re.search(r"\*\*Speaker notes:\*\*\n((?:>.*\n?)+)", block)
        assert match, f"missing speaker notes for page {page}"
        notes[int(page)] = "\n".join(
            line.removeprefix("> ").rstrip() for line in match.group(1).splitlines() if line.strip()
        )
    assert sorted(notes) == list(range(1, 15)), notes.keys()
    return notes


def prepare_for_publication(deck, notes):
    # Discard converter notes, then attach the checked talk notes for pages 1-14.
    for slide in deck.slides:
        for rel in list(slide.part.rels.values()):
            if rel.reltype == RT.NOTES_SLIDE:
                slide.part.drop_rel(rel.rId)
    for page, text in notes.items():
        deck.slides[page - 1].notes_slide.notes_text_frame.text = text

    props = deck.core_properties
    props.title = "Detecting offensive Turkish tweets with 750 labels"
    props.author = "Vesile Han, Gürkan Göztepeli, Mert Uğur, Utku Gökçek"
    props.last_modified_by = "Team 10"
    props.comments = ""
    props.created = props.modified = datetime.now(timezone.utc)


def main():
    out = Path(__file__).parent / "output"
    deck = Presentation(out / "slides.pptx")
    for slide in deck.slides:
        for shape in slide.shapes:
            if not shape.has_text_frame or not shape.text:
                continue
            shape.text_frame.auto_size = MSO_AUTO_SIZE.NONE
            for paragraph in shape.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
    prepare_for_publication(deck, load_speaker_notes())
    deck.save(out / "OffensEval-TR.pptx")


if __name__ == "__main__":
    main()
