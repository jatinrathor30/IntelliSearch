import hashlib
import json
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import faiss
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from backend.retrieval.scope_filter import (
    extract_query_scope,
    resolve_company_scope,
    filter_by_company,
    filter_by_department_applicability,
)
from backend.ingestion.pdf_loader import extract_text_from_pdf
from backend.ingestion.text_chunker import create_chunks
from backend.retrieval.faiss_search import (
    MODEL_NAME,
    CANDIDATE_K,
    HYBRID_TOP_K,
    RERANK_TOP_K,
    RRF_K,
    INDEX_PATH,
    METADATA_PATH,
    STORE_PATH,
    load_faiss_index,
    hybrid_search,
    apply_source_name_boost,
)
from backend.retrieval.bm25_search import build_bm25_index
from backend.reranking.reranker import load_reranker, rerank_results
from backend.generation.llm import generate_answer
from backend.document_authority import (
    get_document_records,
    update_document_authority,
    build_authority_recommendation,
)


# ==========================================
# CONFIGURATION
# ==========================================

EMBEDDING_MODEL_NAME = MODEL_NAME
DOCUMENTS_PATH = Path("data/documents")
MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB


# ==========================================
# DOCUMENT DUPLICATE CHECK
# ==========================================

def get_existing_document_hashes(metadata):
    """Find SHA-256 hashes of documents already indexed in FAISS."""

    hashes = set()

    for item in metadata:
        stored_hash = item.get("sha256")
        if stored_hash:
            hashes.add(stored_hash)

    indexed_sources = {
        item.get("source")
        for item in metadata
        if item.get("source")
    }

    for source in indexed_sources:
        existing_path = DOCUMENTS_PATH / source
        if existing_path.is_file():
            existing_hash = hashlib.sha256(
                existing_path.read_bytes()
            ).hexdigest()
            hashes.add(existing_hash)

    return hashes


# ==========================================
# SOURCE DEDUPLICATION
# ==========================================

def prepare_deduplicated_sources(reranked_results):
    """
    Group retrieved chunks by document and page.

    Multiple chunks from the same document page become one source entry.
    The original reranked chunks are not modified.
    """

    grouped_sources = {}

    for chunk in reranked_results:
        source_key = (
            chunk["source"],
            chunk["page_number"],
        )

        if source_key not in grouped_sources:
            grouped_sources[source_key] = {
                "source": chunk["source"],
                "page_number": chunk["page_number"],
                "content_parts": [],
                "faiss_score": chunk.get("faiss_score"),
                "bm25_score": chunk.get("bm25_score"),
                "rrf_score": chunk.get("rrf_score"),
                "rerank_score": chunk.get("rerank_score"),
            }

        source = grouped_sources[source_key]
        content = chunk["text"].strip()

        if content and content not in source["content_parts"]:
            source["content_parts"].append(content)

        score_names = [
            "faiss_score",
            "bm25_score",
            "rrf_score",
            "rerank_score",
        ]

        for score_name in score_names:
            new_score = chunk.get(score_name)
            old_score = source.get(score_name)

            if new_score is not None and (
                old_score is None or new_score > old_score
            ):
                source[score_name] = new_score

    sources = []
    for source in grouped_sources.values():
        sources.append({
            "source": source["source"],
            "page_number": source["page_number"],
            "content": "\n\n---\n\n".join(source["content_parts"]),
            "faiss_score": source["faiss_score"],
            "bm25_score": source["bm25_score"],
            "rrf_score": source["rrf_score"],
            "rerank_score": source["rerank_score"],
        })

    return sources


# ==========================================
# LOAD RAG COMPONENTS AT STARTUP
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\nInitializing IntelliSearch...")

    print("\nLoading FAISS index...")
    index, metadata = load_faiss_index()

    print("\nLoading embedding model...")
    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu",
    )

    print("\nBuilding BM25 index...")
    bm25 = build_bm25_index(metadata)

    print("\nLoading cross-encoder...")
    reranker = load_reranker()

    app.state.index = index
    app.state.metadata = metadata
    app.state.embedding_model = embedding_model
    app.state.bm25 = bm25
    app.state.reranker = reranker
    app.state.rag_ready = True

    print("\nIntelliSearch initialized successfully!")

    yield

    app.state.rag_ready = False
    print("\nIntelliSearch shutting down...")


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="IntelliSearch API",
    description="Enterprise Knowledge Assistant powered by RAG",
    version="1.0.0",
    lifespan=lifespan,
)


# ==========================================
# REQUEST MODELS
# ==========================================

class QuestionRequest(BaseModel):
    query: str


class AuthorityUpdateRequest(BaseModel):
    source: str
    authority_label: str
    priority: int
    status: str | None = None
    version: str | None = None
    effective_date: str | None = None
    expiry_date: str | None = None
    approved_by: str | None = None


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to IntelliSearch API",
        "status": "running",
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "rag_ready": getattr(app.state, "rag_ready", False),
    }


# ==========================================
# DOCUMENT AUTHORITY MANAGEMENT
# ==========================================

@app.get("/documents")
def list_documents():
    if not getattr(app.state, "rag_ready", False):
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline is not ready",
        )

    return {
        "documents": get_document_records(app.state.metadata),
    }


@app.put("/documents/authority")
def set_document_authority(request: AuthorityUpdateRequest):
    if not getattr(app.state, "rag_ready", False):
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline is not ready",
        )

    source = request.source.strip()
    authority_label = request.authority_label.strip()

    if not source or not authority_label:
        raise HTTPException(
            status_code=400,
            detail="Source and authority label are required",
        )

    if request.priority < 1 or request.priority > 100:
        raise HTTPException(
            status_code=400,
            detail="Priority must be between 1 and 100",
        )

    indexed_sources = {
        item.get("source")
        for item in app.state.metadata
        if item.get("source")
    }

    if source not in indexed_sources:
        raise HTTPException(
            status_code=404,
            detail="Document is not present in the index",
        )

    current_document = next(
        (
            document
            for document in get_document_records(app.state.metadata)
            if document["source"] == source
        ),
        None,
    )

    if current_document is None:
        raise HTTPException(
            status_code=404,
            detail="Document metadata not found",
        )

    # Preserve existing settings when optional fields are omitted.
    status = (
        request.status
        if request.status is not None
        else current_document["status"]
    )
    version = (
        request.version
        if request.version is not None
        else current_document["version"]
    )
    effective_date = (
        request.effective_date
        if request.effective_date is not None
        else current_document["effective_date"]
    )
    expiry_date = (
        request.expiry_date
        if request.expiry_date is not None
        else current_document["expiry_date"]
    )
    approved_by = (
        request.approved_by
        if request.approved_by is not None
        else current_document["approved_by"]
    )

    if status == "Approved" and not approved_by.strip():
        raise HTTPException(
            status_code=400,
            detail="Approver name is required for approved documents",
        )

    try:
        settings = update_document_authority(
            source=source,
            authority_label=authority_label,
            priority=request.priority,
            status=status,
            version=version,
            effective_date=effective_date,
            expiry_date=expiry_date,
            approved_by=approved_by,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return {
        "message": "Document lifecycle settings updated successfully",
        "source": source,
        **settings,
    }


# ==========================================
# ASK QUESTION
# ==========================================

@app.post("/ask")
def ask_question(request: QuestionRequest):
    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty",
        )

    if not getattr(app.state, "rag_ready", False):
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline is not ready",
        )

    try:
                # STEP 0: Extract company and department scope.
        scope = extract_query_scope(query)

        print("\nDetected query scope:", scope)

        # Resolve against the entire indexed inventory before retrieval.
        # Do not let retrieval scores or authority priorities choose a company.
        scope = resolve_company_scope(scope, app.state.metadata)
        if scope["scope_status"] in (
            "multiple_requested", "clarification_required"
        ):
            available = ", ".join(scope["available_companies"]) or "none configured"
            return {
                "question": query,
                "answer": (
                    "Please specify one company for this question. "
                    f"Recognized indexed companies: {available}. "
                    "Example: What is the maximum number of work from home "
                    "days per week for Northwind Engineering employees?"
                ),
                "sources": [],
                "authority_recommendation": None,
                "scope": scope,
            }
        
        # STEP 1: Hybrid retrieval.
        print("\nSearching using FAISS + BM25...")
        results = hybrid_search(
            query,
            app.state.index,
            app.state.metadata,
            app.state.embedding_model,
            app.state.bm25,
            top_k=HYBRID_TOP_K,
            candidate_k=CANDIDATE_K,
            rrf_k=RRF_K,
        )
                # STEP 1B: Remove cross-company evidence.
        original_count = len(results)

        results = filter_by_company(
            results,
            scope,
        )

        results = filter_by_department_applicability(
            results,
            scope,
        )

        print("Scope-filtered chunks:", len(results))

        print(
            "Company scope filtering:",
            original_count,
            "->",
            len(results),
            "chunks"
        )

        if not results:
            return {
                "question": query,
                "answer": "No relevant information found for the selected company.",
                "sources": [],
                "authority_recommendation": None,
                "scope": scope,
            }

        print("Hybrid search retrieved", len(results), "chunks.")

        # STEP 2: Cross-Encoder reranking.
        print("\nReranking retrieved chunks...")
        reranked_results = rerank_results(
            query,
            results,
            app.state.reranker,
            top_k=RERANK_TOP_K,
        )
        reranked_results = apply_source_name_boost(
            query,
            reranked_results,
        )
        print(
            "Reranking and source-aware ordering completed. Final chunks:",
            len(reranked_results),
        )

        # STEP 3: LLM answer generation.
        print("\nGenerating answer...")
        answer = generate_answer(
            query,
            reranked_results,
            conflict_chunks=results,
        )

        # STEP 4: Build and apply authority recommendation.
        authority_recommendation = build_authority_recommendation(
            answer,
            app.state.metadata,
        )
        answer = apply_authority_recommendation(
            answer,
            authority_recommendation,
        )

        # STEP 5: Prepare deduplicated source entries.
        sources = prepare_deduplicated_sources(reranked_results)

        # STEP 6: Return response.
        return {
            "question": query,
            "answer": answer,
            "sources": sources,
            "authority_recommendation": authority_recommendation,
            "scope": scope,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(error)}",
        ) from error


# ==========================================
# AUTHORITY-AWARE ANSWER RESOLUTION
# ==========================================

def apply_authority_recommendation(answer, recommendation):
    """
    Apply an authority decision to a conflict report.

    For a unique approved winner, append its matched answer value.
    For equal highest priorities, report ambiguity without selecting
    a winner.
    """

    if not answer or not recommendation:
        return answer

    if "CONFLICT" not in answer.upper():
        return answer

    status = recommendation.get("status")

    document_blocks = re.split(
        r"(?=^Document\s+\d+\s*:)",
        answer,
        flags=re.MULTILINE,
    )

    conflict_entries = {}

    for block in document_blocks:
        source_match = re.search(
            r"^Source:\s*(.+?)\s*$",
            block,
            flags=re.MULTILINE,
        )
        value_match = re.search(
            r"^Answer:\s*(.+?)\s*$",
            block,
            flags=re.MULTILINE,
        )
        pages_match = re.search(
            r"^Pages:\s*(.+?)\s*$",
            block,
            flags=re.MULTILINE,
        )

        if not source_match or not value_match:
            continue

        source_name = Path(
            source_match.group(1).strip().replace("\\", "/")
        ).name
        source_name = re.sub(
            r"^[a-fA-F0-9]{32}_",
            "",
            source_name,
        )

        conflict_entries[source_name.casefold()] = {
            "source": source_name,
            "value": value_match.group(1).strip(),
            "pages": pages_match.group(1).strip() if pages_match else None,
        }

    report_body = re.split(
        r"\n\s*Conclusion:\s*",
        answer,
        maxsplit=1,
    )[0].rstrip()

    # Case 1: Multiple eligible documents share the highest priority.
    if status == "ambiguous":
        candidates = recommendation.get("candidates", [])

        ambiguity_lines = [
            "",
            "",
            "AUTHORITY STATUS: AMBIGUOUS",
            "",
            recommendation.get(
                "message",
                "Multiple approved documents share the highest configured authority priority.",
            ),
            "",
            "No single answer has been selected. The tied documents contain:",
        ]

        matched_candidate_count = 0

        for candidate in candidates:
            display_name = candidate.get("display_name") or Path(
                candidate.get("source", "")
            ).name
            display_name = re.sub(
                r"^[a-fA-F0-9]{32}_",
                "",
                display_name,
            )

            entry = conflict_entries.get(display_name.casefold())

            ambiguity_lines.extend([
                "",
                f"Document: {display_name}",
                f"Authority: {candidate.get('authority_label', 'N/A')}",
                f"Priority: {candidate.get('priority', 'N/A')}",
                f"Status: {candidate.get('status', 'N/A')}",
            ])

            if entry:
                matched_candidate_count += 1
                ambiguity_lines.append(
                    f"Conflicting value: {entry['value']}"
                )
                if entry.get("pages"):
                    ambiguity_lines.append(
                        f"Supporting page(s): {entry['pages']}"
                    )
            else:
                ambiguity_lines.append(
                    "Conflicting value: Not found in the generated conflict report."
                )

        ambiguity_lines.extend([
            "",
            "Please review the tied documents and update their authority priorities "
            "or approval settings. IntelliSearch has not chosen either value.",
            "",
            "The original conflict report is retained above for transparency.",
        ])

        if candidates and matched_candidate_count == 0:
            print(
                "Ambiguity response created, but no candidate values matched "
                "the conflict report."
            )

        return report_body + "\n".join(ambiguity_lines)

    # Case 2: One approved, currently effective document is the unique winner.
    if status not in ("Approved", "recommended"):
        return answer

    recommended_document = recommendation.get("recommended_document")
    if not recommended_document:
        return answer

    recommended_document = Path(
        recommended_document.replace("\\", "/")
    ).name
    recommended_document = re.sub(
        r"^[a-fA-F0-9]{32}_",
        "",
        recommended_document,
    )

    selected_entry = conflict_entries.get(
        recommended_document.casefold()
    )

    # Never invent a value if the source/value pair cannot be matched.
    if not selected_entry:
        print(
            "Authority resolution skipped: recommended document "
            "could not be matched to a conflict entry."
        )
        return answer

    version = recommendation.get("version", "N/A")
    priority = recommendation.get("priority", "N/A")
    authority_label = recommendation.get("authority_label", "N/A")
    approved_by = recommendation.get("approved_by", "N/A")
    effective_date = recommendation.get("effective_date", "N/A")
    expiry_date = recommendation.get("expiry_date", "N/A")

    resolution = [
        "",
        "",
        "AUTHORITY-BASED RESOLUTION",
        "",
        "The following document has the highest configured authority "
        "among the eligible conflicting documents:",
        "",
        f"Recommended answer: {selected_entry['value']}",
        f"Selected document: {recommended_document}",
        f"Authority: {authority_label}",
        f"Priority: {priority}",
        f"Version: {version}",
        f"Approved by: {approved_by}",
        f"Effective date: {effective_date}",
        f"Expiry date: {expiry_date}",
    ]

    if selected_entry.get("pages"):
        resolution.append(
            f"Supporting page(s): {selected_entry['pages']}"
        )

    resolution.extend([
        "",
        "The other conflicting document values are retained above "
        "for transparency.",
        "",
        "This recommendation uses configured approval status, validity "
        "dates, and priority. It does not independently verify the "
        "authenticity of the approval.",
    ])

    print("Authority-based resolution applied successfully.")
    return report_body + "\n".join(resolution)


# ==========================================
# UPLOAD AND INGEST PDF
# ==========================================

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    if not getattr(app.state, "rag_ready", False):
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline is not ready",
        )

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is missing",
        )

    safe_filename = Path(
        file.filename.replace("\\", "/")
    ).name

    if Path(safe_filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported",
        )

    file_content = await file.read(MAX_UPLOAD_SIZE + 1)

    if len(file_content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 20 MB limit",
        )

    if not file_content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty",
        )

    document_sha256 = hashlib.sha256(file_content).hexdigest()

    existing_hashes = get_existing_document_hashes(
        app.state.metadata
    )

    if document_sha256 in existing_hashes:
        raise HTTPException(
            status_code=409,
            detail="This document has already been indexed.",
        )

    DOCUMENTS_PATH.mkdir(parents=True, exist_ok=True)

    unique_filename = f"{uuid.uuid4().hex}_{safe_filename}"
    pdf_path = DOCUMENTS_PATH / unique_filename
    pdf_path.write_bytes(file_content)

    try:
        # STEP 1: Extract PDF text.
        print("\nExtracting PDF text...")
        pages = extract_text_from_pdf(str(pdf_path))

        if not pages:
            raise ValueError("No readable text found in PDF")

        # STEP 2: Create chunks.
        print("Creating chunks...")
        chunks = create_chunks(
            pages,
            chunk_size=500,
            overlap=100,
        )

        if not chunks:
            raise ValueError("No text chunks generated")

        # STEP 3: Assign unique chunk IDs.
        starting_id = len(app.state.metadata)
        for i, chunk in enumerate(chunks):
            chunk["chunk_id"] = starting_id + i

        # STEP 4: Generate normalized embeddings.
        print("Generating embeddings...")
        texts = [chunk["text"] for chunk in chunks]

        vectors = app.state.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)

        # STEP 5: Prepare metadata.
        new_metadata_entries = []
        for chunk in chunks:
            new_metadata_entries.append({
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "source": unique_filename,
                "page_number": chunk["metadata"]["page_number"],
                "sha256": document_sha256,
            })

        updated_metadata = (
            app.state.metadata + new_metadata_entries
        )

        # STEP 6: Copy existing FAISS index and add new vectors.
        updated_index = faiss.clone_index(app.state.index)
        updated_index.add(vectors)

        # STEP 7: Build updated BM25 index.
        updated_bm25 = build_bm25_index(updated_metadata)

        # STEP 8: Save updated indexes to temporary files.
        STORE_PATH.mkdir(parents=True, exist_ok=True)

        temp_index_path = INDEX_PATH.with_name("faiss_temp.index")
        temp_metadata_path = METADATA_PATH.with_name("metadata_temp.json")

        faiss.write_index(updated_index, str(temp_index_path))

        with open(
            temp_metadata_path,
            "w",
            encoding="utf-8",
        ) as output_file:
            json.dump(
                updated_metadata,
                output_file,
                indent=4,
                ensure_ascii=False,
            )

        # Replace saved files after both temporary files are written.
        temp_index_path.replace(INDEX_PATH)
        temp_metadata_path.replace(METADATA_PATH)

        # STEP 9: Update running application state.
        app.state.index = updated_index
        app.state.metadata = updated_metadata
        app.state.bm25 = updated_bm25

        print("Document successfully indexed!")

        return {
            "message": "Document ingested successfully",
            "filename": unique_filename,
            "pages_processed": len(pages),
            "chunks_created": len(chunks),
            "total_chunks_in_index": len(updated_metadata),
        }

    except Exception as error:
        if pdf_path.exists():
            pdf_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=f"Document ingestion failed: {str(error)}",
        ) from error

    finally:
        await file.close()
