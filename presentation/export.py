from pathlib import Path
from pptx import Presentation
from pptx.enum.text import PP_ALIGN, MSO_AUTO_SIZE
out=Path(__file__).parent/'output'
deck=Presentation(out/'slides.pptx')
for slide in deck.slides:
    assert slide.notes_slide.notes_text_frame.text.strip()
    for shape in slide.shapes:
        if not shape.has_text_frame or not shape.text: continue
        shape.text_frame.auto_size=MSO_AUTO_SIZE.NONE
        for p in shape.text_frame.paragraphs:
            p.alignment=PP_ALIGN.LEFT
            for run in p.runs:
                run.font.name='Times New Roman'
deck.save(out/'OffensEval-TR.pptx')
