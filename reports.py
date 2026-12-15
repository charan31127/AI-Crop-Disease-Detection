"""Generate a field reference PDF from a saved CropLens result."""
from datetime import datetime, timezone
from io import BytesIO
from xml.sax.saxutils import escape, quoteattr

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Flowable, Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


FOREST = colors.HexColor("#174735")
GREEN = colors.HexColor("#286245")
INK = colors.HexColor("#152d23")
MUTED = colors.HexColor("#466055")
LINE = colors.HexColor("#dce7dd")
PALE = colors.HexColor("#edf5ed")
PAPER_GREEN = colors.HexColor("#f6f9f5")
AMBER = colors.HexColor("#fff2dc")


class ScoreBar(Flowable):
    """A compact, print-friendly bar alongside each numbered score."""

    def __init__(self, confidence, first):
        super().__init__()
        self.width = 64
        self.height = 8
        self.confidence = min(100, max(0, confidence))
        self.first = first

    def draw(self):
        self.canv.setFillColor(LINE)
        self.canv.roundRect(0, 1, self.width, 5, 2, fill=1, stroke=0)
        if self.confidence:
            self.canv.setFillColor(GREEN if self.first else colors.HexColor("#83a88e"))
            self.canv.rect(0, 1, self.width * self.confidence / 100, 5, fill=1, stroke=0)


def build_report(record, predictions, details, application_name, screening_note, uncertainty_note):
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=42, rightMargin=42, topMargin=68, bottomMargin=48,
        title=f"{application_name} | Leaf analysis report", author=application_name,
    )
    # Platypus frames add six points of padding on both sides.
    width = document.width - 12

    def style(name, size, leading, color=INK, bold=False, **kwargs):
        return ParagraphStyle(name, fontName="Helvetica-Bold" if bold else "Helvetica",
                              fontSize=size, leading=leading, textColor=color, **kwargs)

    title = style("Title", 25, 29, INK, bold=True, spaceAfter=4, keepWithNext=True)
    heading = style("Section", 12, 15, FOREST, bold=True, spaceBefore=9, spaceAfter=4, keepWithNext=True)
    small = style("Meta", 8.5, 11, MUTED)
    label = style("Label", 8.3, 11, GREEN, bold=True, spaceAfter=2)
    disease = style("Prediction", 20, 23, FOREST, bold=True, spaceAfter=4)
    confidence = style("Confidence", 17, 19, FOREST, bold=True)
    body = style("Body", 9.5, 12.7)
    compact = style("Compact", 10, 13.8)
    right = style("Right", 9, 12, FOREST, bold=True, alignment=TA_RIGHT)

    def p(text, appearance=body):
        return Paragraph(escape(text), appearance)

    def timestamp(value):
        return value.strftime("%d %b %Y, %H:%M UTC")

    def box(content, background):
        item = Table([[content]], colWidths=[width])
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), background),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        return item

    photo = Image(BytesIO(record["image"]))
    scale = min(155 / photo.imageWidth, 128 / photo.imageHeight)
    photo.drawWidth = photo.imageWidth * scale
    photo.drawHeight = photo.imageHeight * scale
    photo.hAlign = "CENTER"

    analyzed = timestamp(datetime.fromisoformat(record["created_at"]).astimezone(timezone.utc))
    generated = timestamp(datetime.now(timezone.utc))
    overview = [
        p(f"{record['crop']}  /  {details['kind']}", label),
        p(record["disease"], disease), p(details["agent"], small),
        Spacer(1, 5), p(f"{record['confidence']:.2f}%", confidence), p("Top model confidence", small),
    ]
    summary = Table([[[photo, Spacer(1, 3), p("Uploaded leaf image", small)], overview]],
                    colWidths=[180, width - 180])
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), PAPER_GREEN),
        ("BACKGROUND", (1, 0), (1, 0), PALE),
        ("BOX", (0, 0), (-1, -1), .5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 11),
        ("RIGHTPADDING", (0, 0), (-1, -1), 11),
    ]))

    ranked_rows = [
        [p(str(index), label), p(f"{item['crop']} / {item['disease']}", compact),
         ScoreBar(item["confidence"], index == 1), p(f"{item['confidence']:.2f}%", right)]
        for index, item in enumerate(predictions, 1)
    ]
    table = Table(ranked_rows, colWidths=[27, width - 167, 78, 62])
    table.setStyle(TableStyle([
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [PALE, colors.white, PAPER_GREEN]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))

    status_note = (
        "Model confidence measures the relative match to the supported classes. "
        "Even a high score needs field confirmation before management decisions."
    )
    if uncertainty_note:
        status_note = f"Low-confidence prediction. {uncertainty_note} {screening_note}"

    context_title = "Scouting context" if details["kind"] == "Healthy class" else "Conditions and scouting"
    comparison_title = "Natural variation" if details["kind"] == "Healthy class" else "Similar symptoms"
    guide = [
        [[p("What to look for", label), *(p(f"- {sign}", compact) for sign in details["signs"])],
         [p(context_title, label), p(details["context"], compact)]],
        [[p(comparison_title, label), p(details["lookalikes"], compact)],
         [p("What to do next", label), p(details["actions"], compact)]],
    ]
    guidance = Table(guide, colWidths=[width / 2, width / 2], hAlign="LEFT")
    guidance.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), .5, LINE),
        ("BACKGROUND", (1, 1), (1, 1), PAPER_GREEN),
    ]))
    link = Paragraph(
        f'<link href={quoteattr(details["source_url"])} color="#286245">'
        f'<u>{escape(details["source_name"])}</u></link>', small,
    )
    story = [
        p("Leaf analysis report", title), p(f"Analyzed {analyzed}   |   Generated {generated}", small),
        Spacer(1, 9), summary, p("Top 3 predictions", heading), table, Spacer(1, 7),
        box(p(status_note, compact), AMBER if uncertainty_note else PALE),
        p("Field guide", heading), p(details["description"], compact), Spacer(1, 6), guidance,
        Spacer(1, 7), p("Dataset reference" if details["kind"] == "Healthy class" else "Field reference", label),
        link,
    ]

    def page_chrome(canvas, doc):
        page_width, page_height = A4
        left = 48
        right_edge = page_width - left
        canvas.setFillColor(FOREST)
        canvas.rect(0, page_height - 48, page_width, 48, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 15)
        canvas.drawString(left, page_height - 31, "CropLens")
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(right_edge, page_height - 29, "AI crop screening")
        canvas.setStrokeColor(LINE)
        canvas.line(left, 37, right_edge, 37)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        record_id = record["id"].replace("-", "")[:12]
        canvas.drawString(left, 24, f"VGG19 / PlantVillage  |  Record {record_id}")
        canvas.drawRightString(right_edge, 24, f"Page {doc.page}")

    document.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)
    buffer.seek(0)
    return buffer
