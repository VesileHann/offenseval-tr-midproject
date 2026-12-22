"""Prepare a public copy of the Team 10 deck from the Typst conversion."""
from datetime import datetime, timezone
from pathlib import Path

from pptx import Presentation
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT


def prepare_for_publication(deck):
    # Discard private notes even when the converter creates notes pages.
    for slide in deck.slides:
        for rel in list(slide.part.rels.values()):
            if rel.reltype == RT.NOTES_SLIDE:
                slide.part.drop_rel(rel.rId)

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
    prepare_for_publication(deck)
    deck.save(out / "OffensEval-TR.pptx")


if __name__ == "__main__":
    main()
