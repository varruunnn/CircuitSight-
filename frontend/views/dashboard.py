"""Dashboard & Inspection History view."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from frontend.api_client import (
    ApiError,
    fetch_file_bytes,
    fetch_report_pdf,
    get_stats,
    list_inspections,
    list_products,
    list_revisions,
)

DEFECT_CLASSES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
CLASS_COLORS = {
    "open": "#ef4444",
    "short": "#f97316",
    "mousebite": "#eab308",
    "spur": "#22c55e",
    "copper": "#3b82f6",
    "pin-hole": "#a855f7",
}


def render() -> None:
    st.title("Dashboard & Inspection History")
    st.caption("Overview of registered products, golden references, inspections, and detected defects.")

    try:
        stats = get_stats()
    except ApiError as exc:
        st.error(str(exc))
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Inspections", stats["total_inspections"])
    c2.metric("Defects Detected", stats["total_defects"])
    c3.metric("PCB Products", stats["total_products"])
    c4.metric("Product Revisions", stats["total_revisions"])

    st.caption(f"Deployed model version: **`{stats.get('deployed_model_name') or 'Not seeded'}`**")

    # Defect distribution chart
    dist = stats.get("defect_distribution", {})
    if dist:
        fig = px.bar(
            x=list(dist.keys()),
            y=list(dist.values()),
            color=list(dist.keys()),
            color_discrete_map=CLASS_COLORS,
            labels={"x": "Defect Class", "y": "Count"},
            title="Detected Defect Distribution (All Inspections)",
        )
        fig.update_layout(showlegend=False, height=320, margin=dict(t=45, b=30, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No defects logged yet. Go to **Products & References** to add a board, then run **Inspect PCB**.")

    st.subheader("Inspection History")
    products = list_products()
    product_options = {"All Products": None} | {p["name"]: p["id"] for p in products}

    f1, f2, f3, f4 = st.columns(4)
    sel_prod_name = f1.selectbox("Product", list(product_options.keys()))
    sel_prod_id = product_options[sel_prod_name]

    rev_options: dict[str, str | None] = {"All Revisions": None}
    if sel_prod_id:
        for rev in list_revisions(sel_prod_id):
            rev_options[rev["version_label"]] = rev["id"]
    sel_rev_label = f2.selectbox("Revision", list(rev_options.keys()))
    sel_rev_id = rev_options[sel_rev_label]

    sel_status = f3.selectbox("Status", ["All", "completed", "alignment_failed"])
    sel_cls = f4.selectbox("Contains Defect", ["All"] + DEFECT_CLASSES)

    inspections = list_inspections(
        product_id=sel_prod_id,
        revision_id=sel_rev_id,
        status=None if sel_status == "All" else sel_status,
        defect_class=None if sel_cls == "All" else sel_cls,
    )

    if not inspections:
        st.caption("No inspections match the selected filters.")
        return

    for insp in inspections:
        status_icon = "✅" if insp["status"] == "completed" else "⚠️"
        ts = insp["created_at"][:19].replace("T", " ")
        title = (
            f"{status_icon} {insp['product_name']} · {insp['revision_label']} (Ref v{insp['ref_version']}) "
            f"— {insp['defect_count']} defect(s) · NCC {insp['alignment_score']:.3f} · {ts} UTC"
        )
        with st.expander(title):
            m1, m2, m3, m4 = st.columns(4)
            m1.write(f"**Status:** `{insp['status']}`")
            m2.write(f"**Alignment:** `{insp['alignment_method']}` (NCC `{insp['alignment_score']:.4f}`)")
            m3.write(f"**Latency:** `{insp['inference_ms']:.1f} ms`")
            m4.write(f"**Model:** `{insp['model_version_name'] or 'N/A'}`")

            i1, i2, i3, i4 = st.columns(4)
            try:
                i1.image(fetch_file_bytes(insp["reference_image_key"]), caption="Golden Reference", use_container_width=True)
                i2.image(fetch_file_bytes(insp["test_image_key"]), caption="Original Test", use_container_width=True)
                i3.image(fetch_file_bytes(insp["diff_image_key"]), caption="Abs Diff Map", use_container_width=True)
                i4.image(fetch_file_bytes(insp["annotated_image_key"]), caption="Detections", use_container_width=True)
            except ApiError as exc:
                st.warning(str(exc))

            if insp["defects"]:
                st.dataframe(
                    [
                        {
                            "Class": d["defect_class"],
                            "Confidence": round(d["confidence"], 3),
                            "x1": d["x1"],
                            "y1": d["y1"],
                            "x2": d["x2"],
                            "y2": d["y2"],
                        }
                        for d in insp["defects"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

            if st.button("Prepare PDF Report", key=f"prep_pdf_{insp['id']}"):
                pdf_bytes = fetch_report_pdf(insp["id"])
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"circuitsight_{insp['id'][:8]}.pdf",
                    mime="application/pdf",
                    key=f"dl_pdf_{insp['id']}",
                )
