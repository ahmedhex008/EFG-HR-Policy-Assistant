import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="HR Policy Assistant", page_icon="📚")
st.title("HR Policy Assistant")
st.caption("Answers are grounded in the provided Horizon Financial Services HR policies.")

question = st.text_area("Ask a question", placeholder="How many annual leave days do I get after 6 years?")

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Searching policies..."):
                response = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=120)
            response.raise_for_status()
            data = response.json()
            st.subheader("Answer")
            st.write(data["answer"])

            if data.get("sources"):
                st.subheader("Sources")
                for source in data["sources"]:
                    st.markdown(
                        f"- **{source['document']}** — {source['section']} "
                        f"(`{source['document_id']}`)"
                    )
            else:
                st.info("No supporting policy source was found.")
        except requests.RequestException as exc:
            st.error(f"Could not reach the backend API: {exc}")
