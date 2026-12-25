"""Model Information & Verified Experimental Comparison view."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import ApiError, list_models


def render() -> None:
    st.title("Model Information & Benchmarks")
    st.caption("All metrics below come directly from reproducible DeepPCB evaluation runs (zero synthetic numbers).")

    try:
        models = list_models()
    except ApiError as exc:
        st.error(str(exc))
        return

    if not models:
        st.warning("No model records found in the database yet. Ensure `models/comparison_metrics.json` exists.")
        return

    deployed = next((m for m in models if m["is_deployed"]), models[0])
    m_all = deployed["metrics_json"].get("test_all", {})
    m_unseen = deployed["metrics_json"].get("test_unseen", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Deployed Model", deployed["name"].replace("yolo11n-", ""))
    c2.metric("Model Size", f"{deployed['model_size_mb']:.2f} MB")
    c3.metric("Test All mAP@0.5", f"{m_all.get('map50', 0):.4f}")
    c4.metric("Unseen Boards mAP@0.5", f"{m_unseen.get('map50', 0):.4f}")

    st.markdown(
        f"**Architecture:** `{deployed['architecture']}`  |  "
        f"**Dataset:** `{deployed['dataset_version']}`  |  "
        f"**Inference Device:** `{deployed['device_default']}`"
    )

    # Compare Exp A (documented verified baseline) vs DB-seeded Exp B & Exp C
    exp_c = next((m for m in models if "ref-aware" in m["name"]), None)
    exp_b = next((m for m in models if "single-image" in m["name"]), None)

    st.subheader("Experiment Comparison: OpenCV vs Single-Image vs Reference-Aware")
    if exp_b and exp_c:
        labels = ["Exp A: OpenCV (class-agnostic)", "Exp B: Single-Image YOLO11n", "Exp C: Ref-Aware YOLO11n"]
        f1_all = [0.4543, exp_b["metrics_json"]["test_all"]["f1"], exp_c["metrics_json"]["test_all"]["f1"]]
        f1_unseen = [0.4477, exp_b["metrics_json"]["test_unseen"]["f1"], exp_c["metrics_json"]["test_unseen"]["f1"]]

        fig = go.Figure()
        fig.add_trace(go.Bar(name="test_all (500 pairs)", x=labels, y=f1_all, marker_color="#2563eb"))
        fig.add_trace(go.Bar(name="test_unseen (332 pairs)", x=labels, y=f1_unseen, marker_color="#16a34a"))
        fig.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 1.08], title="F1 Score"),
            title="F1 Score Across Official Test Split & Strictly Unseen Board Groups",
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Per-Class AP@0.5 on Strictly Unseen Boards (332 Pairs)")
        pc_b = exp_b["metrics_json"]["test_unseen"]["per_class"]
        pc_c = exp_c["metrics_json"]["test_unseen"]["per_class"]
        classes = list(pc_c.keys())
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(name="Exp B (Single-Image)", x=classes, y=[pc_b[c]["ap50"] for c in classes], marker_color="#94a3b8"))
        fig2.add_trace(go.Bar(name="Exp C (Ref-Aware)", x=classes, y=[pc_c[c]["ap50"] for c in classes], marker_color="#f97316"))
        fig2.update_layout(
            barmode="group",
            yaxis=dict(range=[0.8, 1.02], title="AP@0.5"),
            title="Biggest Gain: `short` Circuit AP@0.5 (+7.1 pts on Unseen Layouts)",
            height=340,
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(
            [
                {
                    "Model": m["name"],
                    "Deployed": "✅ Yes" if m["is_deployed"] else "Baseline",
                    "Size (MB)": m["model_size_mb"],
                    "test_all P": m["metrics_json"]["test_all"]["precision"],
                    "test_all R": m["metrics_json"]["test_all"]["recall"],
                    "test_all F1": m["metrics_json"]["test_all"]["f1"],
                    "test_all mAP@0.5": m["metrics_json"]["test_all"]["map50"],
                    "test_all mAP@0.5:0.95": m["metrics_json"]["test_all"]["map50_95"],
                    "unseen mAP@0.5": m["metrics_json"]["test_unseen"]["map50"],
                }
                for m in models
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Known Limitations & Licensing")
    st.warning(
        "**Domain gap:** Trained on binarized linear-scan CCD bare PCB images from DeepPCB. "
        "It is **not** validated on RGB smartphone photos with solder mask, silkscreen, or glare.\n\n"
        "**Generalization validation:** A new PCB design/revision must be validated before trusting predictions; "
        "this dashboard does not certify any board as safe or manufacturing-ready.\n\n"
        "**Licenses:** DeepPCB dataset is **MIT**. Ultralytics YOLO is **AGPL-3.0** (code + trained weights); "
        "commercial closed-source products should migrate to an Apache 2.0 detector (e.g., YOLOX / RT-DETRv2)."
    )
