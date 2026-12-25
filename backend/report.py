"""Pure-Python PDF inspection report generator using ReportLab."""

from __future__ import annotations

import io
from collections import Counter

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.models import Inspection
from backend.storage import resolve_storage_path


def generate_inspection_pdf(inspection: Inspection) -> bytes:
    """Render a clean engineering inspection report PDF and return raw bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"CircuitSight Inspection {inspection.id}",
    )
    styles = getSampleStyleSheet()
    heading_style = ParagraphStyle(
        "CSHeading",
        parent=styles["Heading2"],
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#0f172a"),
    )
    small_style = ParagraphStyle(
        "CSSmall",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#475569"),
    )

    story: list = []
    story.append(Paragraph("CircuitSight — PCB Inspection Report", styles["Title"]))
    story.append(
        Paragraph(
            f"Inspection ID: <b>{inspection.id}</b> | "
            f"Timestamp (UTC): <b>{inspection.created_at.strftime('%Y-%m-%d %H:%M:%S')}</b>",
            small_style,
        )
    )
    story.append(Spacer(1, 10))

    # Metadata summary table
    model_name = inspection.model_version.name if inspection.model_version else "N/A"
    meta_rows = [
        ["Product", inspection.product.name, "Revision", inspection.revision.version_label],
        [
            "Golden Ref Version",
            f"v{inspection.golden_reference.ref_version}",
            "Model Version",
            model_name,
        ],
        [
            "Inspection Status",
            inspection.status,
            "Review Status",
            inspection.review_status,
        ],
        [
            "Alignment Method",
            inspection.alignment_method,
            "Alignment NCC",
            f"{inspection.alignment_score:.4f}",
        ],
        [
            "Total Defects",
            str(inspection.defect_count),
            "Latency (ms)",
            f"{inspection.inference_ms:.1f}",
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[1.35 * inch, 2.0 * inch, 1.35 * inch, 2.0 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_table)

    # Embedded visual comparison grid (2x2)
    story.append(Paragraph("Visual Comparison", heading_style))
    img_w = 3.1 * inch
    img_h = 3.1 * inch

    def _img(key: str) -> RLImage:
        path = resolve_storage_path(key)
        return RLImage(str(path), width=img_w, height=img_h, kind="proportional")

    img_table = Table(
        [
            [
                Paragraph("<b>Golden Reference</b>", small_style),
                Paragraph("<b>Original Tested Image</b>", small_style),
            ],
            [_img(inspection.golden_reference.storage_key), _img(inspection.test_image_key)],
            [
                Paragraph("<b>Difference Map |Aligned - Ref|</b>", small_style),
                Paragraph("<b>Annotated Detections</b>", small_style),
            ],
            [_img(inspection.diff_image_key), _img(inspection.annotated_image_key)],
        ],
        colWidths=[3.35 * inch, 3.35 * inch],
    )
    img_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ]
        )
    )
    story.append(img_table)

    # Defect breakdown table
    story.append(Paragraph("Detected Defects", heading_style))
    if not inspection.defects:
        story.append(
            Paragraph(
                f"No defects detected at confidence threshold {inspection.conf_threshold:.2f}."
                if inspection.status == "completed"
                else f"Inspection flagged: {inspection.alignment_message}",
                styles["Normal"],
            )
        )
    else:
        counts = Counter(d.defect_class for d in inspection.defects)
        summary_text = " | ".join(f"<b>{cls}</b>: {cnt}" for cls, cnt in sorted(counts.items()))
        story.append(Paragraph(f"Summary: {summary_text}", styles["Normal"]))
        story.append(Spacer(1, 6))

        rows = [["#", "Class", "Confidence", "x1", "y1", "x2", "y2"]]
        for idx, d in enumerate(inspection.defects, start=1):
            rows.append(
                [
                    str(idx),
                    d.defect_class,
                    f"{d.confidence:.3f}",
                    f"{d.x1:.1f}",
                    f"{d.y1:.1f}",
                    f"{d.x2:.1f}",
                    f"{d.y2:.1f}",
                ]
            )
        defect_table = Table(rows, repeatRows=1)
        defect_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(defect_table)

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "<b>Important Disclaimer & Limitations:</b> CircuitSight is an automated decision-support "
            "and research tool trained on the binarized DeepPCB dataset. It does <b>not</b> certify "
            "any PCB as safe, defect-free, or manufacturing-ready. All results must be verified by "
            "a qualified human engineer.",
            small_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
