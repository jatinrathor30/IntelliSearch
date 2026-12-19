
import streamlit as st
import requests
from datetime import date

# ==========================================
# CONFIGURATION
# ==========================================

API_URL = "http://127.0.0.1:8000"


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="IntelliSearch",
    page_icon="🔎",
    layout="wide"
)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def fetch_documents():

    try:
        response = requests.get(
            f"{API_URL}/documents",
            timeout=15
        )

        response.raise_for_status()

        return response.json().get("documents", [])

    except requests.exceptions.RequestException as error:

        st.sidebar.error(
            f"Unable to load documents: {error}"
        )

        return []



def display_authority_recommendation(recommendation):

    if not recommendation:
        return

    status = recommendation.get("status")

    st.markdown("### 🏛️ Document Authority")

    # Case 1: An authoritative document was selected
    if status in ("recommended", "Approved"):

        st.success(
            "Highest-authority approved document identified!"
        )

        st.markdown(
            f"**Recommended document:** "
            f"{recommendation.get('recommended_document', 'N/A')}"
        )

        st.markdown(
            f"**Authority:** "
            f"{recommendation.get('authority_label', 'N/A')}"
        )

        st.markdown(
            f"**Priority:** "
            f"{recommendation.get('priority', 'N/A')}"
        )

        st.markdown(
            f"**Version:** "
            f"{recommendation.get('version', 'N/A')}"
        )

        st.markdown(
            f"**Approved by:** "
            f"{recommendation.get('approved_by', 'N/A')}"
        )

        st.markdown(
            f"**Valid from:** "
            f"{recommendation.get('effective_date') or 'Not specified'}"
        )

        st.markdown(
            f"**Valid until:** "
            f"{recommendation.get('expiry_date') or 'Not specified'}"
        )

        st.info(
            recommendation.get("message", "")
        )

    # Case 2: Multiple documents have equal highest priority
    elif status == "ambiguous":

        st.warning(
            recommendation.get(
                "message",
                "Multiple documents have equal authority."
            )
        )

    # Case 3: No eligible approved document
    elif status == "no_eligible_document":

        st.warning(
            recommendation.get(
                "message",
                "No approved and currently effective document found."
            )
        )

    # Case 4: Unexpected status
    else:

        st.warning(
            f"Authority status: {status}"
        )

    # Display candidate comparison
    candidates = recommendation.get("candidates", [])

    if candidates:

        with st.expander("View authority comparison"):

            for document in candidates:

                st.write(
                    f"**{document.get('display_name', 'Unknown document')}**"
                )

                st.write(
                    f"Authority: {document.get('authority_label')}"
                )

                st.write(
                    f"Priority: {document.get('priority')}"
                )

                st.write(
                    f"Status: {document.get('status')}"
                )

                st.write(
                    f"Lifecycle: {document.get('lifecycle_status')}"
                )

                st.divider()

    # Display excluded documents, if any
    excluded = recommendation.get("excluded_candidates", [])

    if excluded:

        with st.expander("View excluded documents"):

            for document in excluded:

                st.write(
                    f"**{document.get('display_name', 'Unknown document')}**"
                )

                st.write(
                    f"Reason: {document.get('lifecycle_status', 'Not eligible')}"
                )

                st.divider()

    notice = recommendation.get("notice")

    if notice:
        st.caption(notice)



def display_sources(sources):

    if not sources:

        st.info(
            "No document sources were retrieved."
        )

        return

    st.markdown("### 📚 Sources")

    for source in sources:

        with st.expander(
            f"📄 {source['source']} - "
            f"Page {source['page_number']}"
        ):

            st.write(source["content"])

            st.caption(
                f"FAISS: {source.get('faiss_score')} | "
                f"BM25: {source.get('bm25_score')} | "
                f"Reranker: {source.get('rerank_score')}"
            )


# ==========================================
# APPLICATION TITLE
# ==========================================

st.title("🔎 IntelliSearch")

st.subheader("Enterprise Knowledge Assistant")

st.write(
    "Upload your PDF documents and ask questions "
    "using AI-powered document search."
)


# ==========================================
# SIDEBAR: DOCUMENT UPLOAD
# ==========================================

st.sidebar.header("📄 Document Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)


if st.sidebar.button("Ingest Document"):

    if uploaded_file is None:

        st.sidebar.warning(
            "Please select a PDF first."
        )

    else:

        try:

            with st.sidebar.spinner(
                "Processing document..."
            ):

                response = requests.post(
                    f"{API_URL}/ingest",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    },
                    timeout=300
                )

            if response.status_code == 200:

                result = response.json()

                st.sidebar.success(
                    "Document uploaded successfully!"
                )

                st.sidebar.write(
                    "Filename:",
                    result["filename"]
                )

                st.sidebar.write(
                    "Pages:",
                    result["pages_processed"]
                )

                st.sidebar.write(
                    "Chunks:",
                    result["chunks_created"]
                )

                st.rerun()

            else:

                st.sidebar.error(
                    response.text
                )

        except requests.exceptions.RequestException as error:

            st.sidebar.error(
                f"Backend connection failed: {error}"
            )



# ==========================================
# SIDEBAR: DOCUMENT AUTHORITY MANAGEMENT
# ==========================================

st.sidebar.divider()
st.sidebar.header("🏛️ Document Authority")

st.sidebar.caption(
    "Manage document authority, approval status, versions "
    "and validity dates. Lower priority numbers mean higher authority."
)

documents = fetch_documents()

if documents:

    selected_document = st.sidebar.selectbox(
        "Select a document",
        options=documents,
        format_func=lambda document: document["display_name"],
        key="selected_authority_document"
    )

    selected_source = selected_document["source"]

    st.sidebar.markdown("**Authority Settings**")

    authority_label = st.sidebar.text_input(
        "Authority Label",
        value=selected_document.get("authority_label", "Unclassified"),
        key=f"authority_label_{selected_source}"
    )

    priority = st.sidebar.number_input(
        "Priority (1 = Highest)",
        min_value=1,
        max_value=100,
        value=int(selected_document.get("priority", 100)),
        step=1,
        key=f"authority_priority_{selected_source}"
    )

    # --------------------------------------
    # DOCUMENT LIFECYCLE SETTINGS
    # --------------------------------------

    st.sidebar.markdown("**Document Lifecycle**")

    statuses = [
        "Draft",
        "Pending Approval",
        "Approved",
        "Expired"
    ]

    current_status = selected_document.get("status", "Draft")

    status_index = (
        statuses.index(current_status)
        if current_status in statuses
        else 0
    )

    status = st.sidebar.selectbox(
        "Approval Status",
        options=statuses,
        index=status_index,
        key=f"status_{selected_source}"
    )

    version = st.sidebar.text_input(
        "Document Version",
        value=selected_document.get("version", "1.0"),
        key=f"version_{selected_source}"
    )

    def parse_optional_date(value):

        if not value:
            return None

        try:
            return date.fromisoformat(value)
        except (ValueError, TypeError):
            return None

    effective_date = st.sidebar.date_input(
        "Effective Date",
        value=parse_optional_date(
            selected_document.get("effective_date")
        ),
        key=f"effective_date_{selected_source}"
    )

    expiry_date = st.sidebar.date_input(
        "Expiry Date",
        value=parse_optional_date(
            selected_document.get("expiry_date")
        ),
        key=f"expiry_date_{selected_source}"
    )

    approved_by = st.sidebar.text_input(
        "Approved By",
        value=selected_document.get("approved_by", ""),
        key=f"approved_by_{selected_source}"
    )

    st.sidebar.caption(
        "Only approved documents that are currently effective "
        "can be considered for authority recommendations."
    )

    # --------------------------------------
    # SAVE SETTINGS
    # --------------------------------------

    if st.sidebar.button(
        "💾 Save Document Settings",
        use_container_width=True
    ):

        if not authority_label.strip():

            st.sidebar.warning(
                "Please enter an authority label."
            )

        elif not version.strip():

            st.sidebar.warning(
                "Please enter a document version."
            )

        elif status == "Approved" and not approved_by.strip():

            st.sidebar.warning(
                "Please enter the approver's name before approving."
            )

        elif (
            effective_date is not None
            and expiry_date is not None
            and expiry_date < effective_date
        ):

            st.sidebar.warning(
                "Expiry date cannot be earlier than effective date."
            )

        else:

            payload = {
                "source": selected_source,
                "authority_label": authority_label.strip(),
                "priority": int(priority),
                "status": status,
                "version": version.strip(),
                "effective_date": (
                    effective_date.isoformat()
                    if effective_date else ""
                ),
                "expiry_date": (
                    expiry_date.isoformat()
                    if expiry_date else ""
                ),
                "approved_by": approved_by.strip()
            }

            try:

                with st.sidebar.spinner(
                    "Saving document settings..."
                ):

                    response = requests.put(
                        f"{API_URL}/documents/authority",
                        json=payload,
                        timeout=15
                    )

                if response.status_code == 200:

                    st.sidebar.success(
                        "Document settings saved successfully!"
                    )

                    st.rerun()

                else:

                    st.sidebar.error(response.text)

            except requests.exceptions.RequestException as error:

                st.sidebar.error(
                    f"Backend connection failed: {error}"
                )

    # --------------------------------------
    # DISPLAY ALL INDEXED DOCUMENTS
    # --------------------------------------

    with st.sidebar.expander("📚 View All Indexed Documents"):

        for document in documents:

            st.write(f"**{document['display_name']}**")

            st.caption(
                f"Authority: {document.get('authority_label')} | "
                f"Priority: {document.get('priority')}"
            )

            st.caption(
                f"Status: {document.get('status')} | "
                f"Lifecycle: {document.get('lifecycle_status')}"
            )

            st.caption(
                f"Version: {document.get('version')} | "
                f"Eligible: {document.get('is_eligible_for_authority')}"
            )

            st.caption(
                f"Effective: {document.get('effective_date') or 'Not set'} | "
                f"Expires: {document.get('expiry_date') or 'Not set'}"
            )

            st.caption(
                f"Approved by: {document.get('approved_by') or 'Not approved'}"
            )

            st.caption(
                f"Chunks: {document.get('chunks')}"
            )

            st.divider()

else:

    st.sidebar.info(
        "No indexed documents found. Upload and ingest a PDF first."
    )


if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            # Show authority recommendation
            display_authority_recommendation(
                message.get("authority_recommendation")
            )

            # Show retrieved sources
            display_sources(
                message.get("sources", [])
            )


# ==========================================
# CHAT INPUT
# ==========================================

question = st.chat_input(
    "Ask a question about your documents..."
)


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "query": question
                    },
                    timeout=300
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]

                sources = result.get(
                    "sources",
                    []
                )

                authority_recommendation = result.get(
                    "authority_recommendation"
                )

                # Display answer
                st.markdown(answer)

                # Display authority recommendation
                display_authority_recommendation(
                    authority_recommendation
                )

                # Display sources
                display_sources(sources)

                # Save complete conversation
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "authority_recommendation": authority_recommendation
                })

            except requests.exceptions.RequestException as error:

                error_message = (
                    f"Unable to connect to IntelliSearch API: {error}"
                )

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                    "authority_recommendation": None
                })
