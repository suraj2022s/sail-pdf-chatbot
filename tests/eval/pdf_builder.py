"""Builds the synthetic eval PDF used by tests/eval — a plain helper module (not a test
file) so both conftest.py and test_retrieval_quality.py can import it directly.

Page text is engineered to match tests/eval/fixtures/qna_set.json. A large block of filler
pages sits between the target facts to create real competition for retrieval — mirroring
the production issue this suite guards against: a short, keyword-heavy fact getting crowded
out by a much larger volume of semantically-unrelated content in the same collection.
"""
import fitz

_INTRO_PAGES = [
    "ACME Rivet Corporation Annual Report, Fiscal Year 1998. "
    "This document summarizes the operations, finances, and outlook of ACME Rivet Corporation.",

    "ACME Rivet Corporation was founded in 1987 by Jane Whitfield, a mechanical engineer "
    "who previously worked for a decade in the aerospace fastener industry before starting "
    "her own manufacturing company.",

    "The company's headquarters is located in Millbrook, a small industrial town known for "
    "its long history of metalworking and fastener manufacturing.",
]

_FILLER_TEMPLATES = [
    "Chapter {n}: the migratory birds crossed the northern ridge at dawn, their calls echoing "
    "across the valley as the morning mist began to lift over the pine forest.",

    "Chapter {n}: the old lighthouse keeper watched the storm gather over the bay, recalling "
    "the many ships his warnings had guided safely past the rocks over the decades.",

    "Chapter {n}: deep beneath the coral reef, schools of silver fish moved in shifting "
    "patterns, scattering whenever a shadow passed overhead from the surface.",

    "Chapter {n}: the mountain village prepared for the harvest festival, stringing lanterns "
    "between the wooden houses as children practiced the traditional dances.",

    "Chapter {n}: the desert caravan pressed onward through the shifting dunes, guided only "
    "by the position of the stars and the memory of routes traveled generations before.",

    "Chapter {n}: rain fell steadily over the ancient library, and the scholars worked late "
    "into the night by candlelight, transcribing verses from crumbling manuscripts.",

    "Chapter {n}: the fishing boats returned at dusk, their nets heavy, as gulls circled "
    "overhead and the harbor slowly filled with the sound of the evening market.",

    "Chapter {n}: high in the mountains, the shepherd counted his flock as the sun dipped "
    "below the ridge, casting long shadows across the terraced fields below.",
]

_TARGET_PAGES = [
    "Compliance Certificate Reference: QRX-88231-Z. This certificate confirms ACME Rivet "
    "Corporation's adherence to ISO 9001 quality management standards, issued by the "
    "National Standards Board after a routine audit.",

    "Product line ZT-940 is a heavy-duty fastener series designed for structural steel "
    "assembly in industrial construction projects, available in several corrosion-resistant "
    "finishes.",
]

NUM_FILLER_PAGES = 250

# Page numbers (1-indexed) that qna_set.json's expected_page values must match:
#   len(_INTRO_PAGES) == 3       -> pages 1-3
#   NUM_FILLER_PAGES  == 250     -> pages 4-253
#   len(_TARGET_PAGES) == 2      -> pages 254-255
PAGES = (
    _INTRO_PAGES
    + [_FILLER_TEMPLATES[i % len(_FILLER_TEMPLATES)].format(n=i + 1) for i in range(NUM_FILLER_PAGES)]
    + _TARGET_PAGES
)


def build_sample_pdf_bytes() -> bytes:
    doc = fitz.open()
    for text in PAGES:
        page = doc.new_page()
        # insert_text (single point, no wrapping) silently truncates at the page edge;
        # insert_textbox wraps within the rect so the full paragraph is preserved.
        page.insert_textbox(fitz.Rect(72, 72, 540, 750), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data
