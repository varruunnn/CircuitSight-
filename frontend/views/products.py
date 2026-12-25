"""PCB Product, Revision, and Golden Reference management view."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import (
    ApiError,
    create_product,
    create_revision,
    fetch_file_bytes,
    list_products,
    list_revisions,
    upload_reference,
)


def render() -> None:
    st.title("Products & Golden References")
    st.caption(
        "Each PCB product revision owns its own versioned golden reference image. "
        "Uploading a new reference archives the older version so historical inspections remain reproducible."
    )

    tab_manage, tab_browse = st.tabs(["Add Product / Revision / Reference", "Browse Registered Boards"])

    with tab_manage:
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("1. Register PCB Product")
            with st.form("create_product_form", clear_on_submit=True):
                p_name = st.text_input("Product Name", placeholder="e.g., Router Board")
                p_sku = st.text_input("SKU / Code (optional)", placeholder="e.g., RB-100")
                p_desc = st.text_area("Description (optional)", placeholder="Main PCB assembly")
                submitted = st.form_submit_button("Create Product", type="primary")
                if submitted:
                    try:
                        res = create_product(p_name, p_sku, p_desc)
                        st.success(f"Created product **{res['name']}**!")
                    except ApiError as exc:
                        st.error(str(exc))

        with col_b:
            st.subheader("2. Create Product Revision")
            try:
                products = list_products()
            except ApiError as exc:
                st.error(str(exc))
                return

            if not products:
                st.info("Register a product first.")
            else:
                prod_map = {p["name"]: p["id"] for p in products}
                with st.form("create_rev_form", clear_on_submit=True):
                    sel_p_name = st.selectbox("Select Product", list(prod_map.keys()))
                    r_label = st.text_input("Revision Label", placeholder="e.g., V1")
                    r_notes = st.text_input("Notes (optional)", placeholder="Initial layout")
                    r_submit = st.form_submit_button("Create Revision", type="primary")
                    if r_submit:
                        try:
                            res = create_revision(prod_map[sel_p_name], r_label, r_notes)
                            st.success(f"Created revision **{res['version_label']}** for **{sel_p_name}**!")
                        except ApiError as exc:
                            st.error(str(exc))

        st.divider()
        st.subheader("3. Upload Golden Reference Image")
        if products:
            prod_map = {p["name"]: p["id"] for p in products}
            sel_prod = st.selectbox("Product for Reference", list(prod_map.keys()), key="ref_prod")
            revs = list_revisions(prod_map[sel_prod])
            if not revs:
                st.info(f"Create a revision under **{sel_prod}** first.")
            else:
                rev_map = {r["version_label"]: r["id"] for r in revs}
                sel_rev = st.selectbox("Revision", list(rev_map.keys()), key="ref_rev")
                uploaded = st.file_uploader(
                    "Golden Reference Image (PNG or JPG — defect-free board)",
                    type=["png", "jpg", "jpeg"],
                    key="ref_uploader",
                )
                if uploaded is not None:
                    st.image(uploaded.getvalue(), caption="Preview", width=320)
                    if st.button("Save Golden Reference", type="primary"):
                        try:
                            ref = upload_reference(
                                rev_map[sel_rev],
                                uploaded.name,
                                uploaded.getvalue(),
                                uploaded.type or "image/png",
                            )
                            st.success(
                                f"Uploaded **Golden Reference v{ref['ref_version']}** "
                                f"({ref['width']}×{ref['height']} px, SHA-256 `{ref['sha256_hash'][:12]}...`)."
                            )
                        except ApiError as exc:
                            st.error(str(exc))

    with tab_browse:
        try:
            products = list_products()
        except ApiError as exc:
            st.error(str(exc))
            return

        if not products:
            st.info("No products registered yet.")
            return

        for prod in products:
            with st.expander(f"📦 {prod['name']}" + (f" ({prod['sku']})" if prod["sku"] else ""), expanded=True):
                if prod["description"]:
                    st.caption(prod["description"])
                revs = list_revisions(prod["id"])
                if not revs:
                    st.caption("No revisions created yet.")
                    continue
                for rev in revs:
                    st.markdown(f"**Revision `{rev['version_label']}`** — {rev['notes'] or 'No notes'}")
                    refs = sorted(rev.get("references", []), key=lambda x: x["ref_version"], reverse=True)
                    if not refs:
                        st.caption("No golden reference uploaded.")
                        continue
                    cols = st.columns(min(4, len(refs)))
                    for col, ref in zip(cols, refs[:4]):
                        badge = "🟢 Active" if ref["is_active"] else "Archived"
                        try:
                            col.image(
                                fetch_file_bytes(ref["storage_key"]),
                                caption=f"v{ref['ref_version']} · {badge} · {ref['width']}×{ref['height']}",
                                use_container_width=True,
                            )
                        except ApiError:
                            col.warning(f"v{ref['ref_version']} unavailable")
