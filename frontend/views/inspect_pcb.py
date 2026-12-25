"""Guided PCB Inspection workflow with zoomable defect crop & PDF export."""

from __future__ import annotations

import io

from PIL import Image
import streamlit as st

from frontend.api_client import (
    ApiError,
    fetch_file_bytes,
    fetch_report_pdf,
    list_products,
    list_revisions,
    run_inspection,
)


def render() -> None:
    st.title("Inspect PCB")
    st.caption(
        "Select the exact product and revision before uploading a tested board so CircuitSight "
        "always compares against the matching golden reference."
    )

    try:
        products = list_products()
    except ApiError as exc:
        st.error(str(exc))
        return

    if not products:
        st.warning("No PCB products found yet. Register one under **Products & References** first.")
        return

    col_sel1, col_sel2, col_sel3 = st.columns([2, 1.5, 1.5])
    prod_map = {p["name"]: p["id"] for p in products}
    sel_prod_name = col_sel1.selectbox("1. Select PCB Product", list(prod_map.keys()))
    sel_prod_id = prod_map[sel_prod_name]

    revs = list_revisions(sel_prod_id)
    if not revs:
        st.warning(f"No revisions found for **{sel_prod_name}**. Create one first.")
        return

    rev_map = {r["version_label"]: r for r in revs}
    sel_rev_label = col_sel2.selectbox("2. Select Revision", list(rev_map.keys()))
    sel_rev = rev_map[sel_rev_label]

    conf_threshold = col_sel3.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)

    active_refs = [r for r in sel_rev.get("references", []) if r["is_active"]]
    if not active_refs:
        st.warning(f"Revision **{sel_rev_label}** has no active golden reference. Upload one first.")
        return
    active_ref = sorted(active_refs, key=lambda r: r["ref_version"], reverse=True)[0]

    # Preview side by side before running
    st.subheader("Preview & Upload")
    prev_l, prev_r = st.columns(2)
    with prev_l:
        st.markdown(f"**Golden Reference** (`{sel_prod_name} · {sel_rev_label} · v{active_ref['ref_version']}`)")
        try:
            ref_bytes = fetch_file_bytes(active_ref["storage_key"])
            st.image(ref_bytes, caption=f"{active_ref['width']}×{active_ref['height']} px", use_container_width=True)
        except ApiError as exc:
            st.error(str(exc))
            return

    with prev_r:
        st.markdown("**3. Upload Tested PCB Image**")
        uploaded = st.file_uploader(
            "Choose a tested PCB scan (matching resolution)",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            st.image(uploaded.getvalue(), caption=f"Uploaded: {uploaded.name}", use_container_width=True)

    run_disabled = uploaded is None
    if st.button("🚀 Run Inspection", type="primary", disabled=run_disabled, use_container_width=True):
        with st.spinner("Aligning board, checking quality gate, and running reference-aware detector..."):
            try:
                result = run_inspection(
                    product_id=sel_prod_id,
                    revision_id=sel_rev["id"],
                    golden_reference_id=active_ref["id"],
                    conf_threshold=conf_threshold,
                    filename=uploaded.name,
                    file_bytes=uploaded.getvalue(),
                    content_type=uploaded.type or "image/png",
                )
                st.session_state["last_inspection"] = result
            except ApiError as exc:
                st.error(str(exc))
                return

    result = st.session_state.get("last_inspection")
    if not result:
        return

    st.divider()
    st.subheader("Inspection Results")

    if result["status"] == "alignment_failed":
        st.error(f"⚠️ **Alignment Quality Gate Failed** — {result['alignment_message']}")
    else:
        st.success(f"✅ Inspection completed — {result['alignment_message']}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Defects Found", result["defect_count"])
    k2.metric("Alignment NCC", f"{result['alignment_score']:.4f}")
    k3.metric("Alignment Method", result["alignment_method"])
    k4.metric("Total Latency", f"{result['inference_ms']:.1f} ms")

    # Fetch result artifacts once for display and zoom crop
    ref_img_bytes = fetch_file_bytes(result["reference_image_key"])
    test_img_bytes = fetch_file_bytes(result["test_image_key"])
    aligned_img_bytes = fetch_file_bytes(result["aligned_image_key"])
    diff_img_bytes = fetch_file_bytes(result["diff_image_key"])
    annotated_img_bytes = fetch_file_bytes(result["annotated_image_key"])

    st.markdown("#### Preprocessing & Alignment Stages")
    p1, p2, p3, p4 = st.columns(4)
    p1.image(ref_img_bytes, caption="1. Golden Reference", use_container_width=True)
    p2.image(test_img_bytes, caption="2. Original Tested", use_container_width=True)
    p3.image(aligned_img_bytes, caption="3. Aligned Tested", use_container_width=True)
    p4.image(diff_img_bytes, caption="4. Abs Diff Map", use_container_width=True)

    st.markdown("#### Annotated Detection Output")
    det_l, det_r = st.columns([1.35, 1])
    with det_l:
        show_boxes = st.toggle("Show detection bounding boxes", value=True)
        st.image(
            annotated_img_bytes if show_boxes else aligned_img_bytes,
            caption=f"Model: {result.get('model_version_name') or 'N/A'} | conf ≥ {result['conf_threshold']:.2f}",
            use_container_width=True,
        )

    with det_r:
        defects = result.get("defects", [])
        if not defects:
            st.info("No defects detected at the selected confidence threshold.")
        else:
            st.markdown("**Per-Class Counts:** " + " · ".join(
                f"`{k}`: **{v}**" for k, v in result.get("class_counts", {}).items()
            ))
            st.dataframe(
                [
                    {
                        "#": idx,
                        "Class": d["defect_class"],
                        "Conf": round(d["confidence"], 3),
                        "BBox": f"({d['x1']:.0f}, {d['y1']:.0f}, {d['x2']:.0f}, {d['y2']:.0f})",
                    }
                    for idx, d in enumerate(defects, start=1)
                ],
                use_container_width=True,
                hide_index=True,
            )

            # Zoom-in inspector for individual defects
            labels = [
                f"#{i}: {d['defect_class']} (conf {d['confidence']:.2f})"
                for i, d in enumerate(defects, start=1)
            ]
            chosen_idx = st.selectbox("Zoom into defect", range(len(labels)), format_func=lambda i: labels[i])
            d = defects[chosen_idx]
            pil_ann = Image.open(io.BytesIO(annotated_img_bytes))
            pad = 35
            crop = pil_ann.crop(
                (
                    max(0, int(d["x1"]) - pad),
                    max(0, int(d["y1"]) - pad),
                    min(pil_ann.width, int(d["x2"]) + pad),
                    min(pil_ann.height, int(d["y2"]) + pad),
                )
            )
            st.image(crop, caption=f"Zoomed View — {d['defect_class']} ({d['confidence']:.2f})", width=260)

        st.divider()
        pdf_bytes = fetch_report_pdf(result["id"])
        st.download_button(
            label="⬇️ Download PDF Inspection Report",
            data=pdf_bytes,
            file_name=f"circuitsight_{result['id'][:8]}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
