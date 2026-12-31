import json
import os

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from src.api.schemas import AnnotatedPdfRequest
from src.services.benchmark_service import reset_benchmark_artifacts
from src.services.pdf_annotator import (
    annotate_pdf_bytes,
    clear_saved_pdfs,
    delete_saved_pdf,
    find_highlight_rects,
    get_pdf_info,
    get_pdf_path,
    render_pdf_page_png,
)
from src.services.supabase_store import supabase_report_store

router = APIRouter(prefix="/api", tags=["documents"])


@router.get("/documents")
def get_all_documents(request: Request):
    pipeline = request.app.state.pipeline
    try:
        cloud_documents = supabase_report_store.list_documents()
        if cloud_documents:
            return [
                {
                    "source": row.get("source_name", "Unknown Document"),
                    "chunks_count": row.get("chunks_count", 0),
                    "full_text": row.get("full_text", ""),
                    "chunks": [],
                    "storage": "supabase+chroma_cloud",
                }
                for row in cloud_documents
            ]
        data = pipeline.vector_store.get_all()
        if not data or not data.get("documents"):
            return []

        documents = data.get("documents", [])
        metadatas = data.get("metadatas", [])
        ids = data.get("ids", [])

        grouped_docs = {}
        for idx, doc_text in enumerate(documents):
            meta = metadatas[idx] if idx < len(metadatas) else {}
            source = meta.get("source", "Unknown Document")
            chunk_idx = meta.get("chunk_index", 0)
            grouped_docs.setdefault(source, []).append({
                "chunk_index": chunk_idx,
                "text": doc_text,
                "id": ids[idx] if idx < len(ids) else f"chunk_{idx}",
            })

        result = []
        for source, chunks in grouped_docs.items():
            chunks.sort(key=lambda x: x["chunk_index"])
            reconstructed_text = "\n\n".join([c["text"] for c in chunks])
            result.append({
                "source": source,
                "chunks_count": len(chunks),
                "full_text": reconstructed_text,
                "chunks": chunks,
                "storage": "chroma_cloud_or_local",
            })
        return result
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.post("/db/clear")
def clear_database(request: Request):
    pipeline = request.app.state.pipeline
    try:
        pipeline.vector_store.clear()
        clear_saved_pdfs()
        supabase_report_store.clear_documents()
        reset_benchmark_artifacts()
        return {
            "status": "success",
            "message": "Vector store database cleared successfully.",
            "benchmark_reset": True,
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.get("/db/inspect")
def inspect_vector_database(
    request: Request,
    source: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = 50,
    include_embeddings: bool = True,
):
    pipeline = request.app.state.pipeline
    try:
        store = getattr(pipeline.vector_store, "store", None)
        collection_obj = getattr(store, "collection", None)
        collection_name = getattr(collection_obj, "name", "rag_documents")
        connection_mode = getattr(
            store,
            "connection_mode",
            "local_fallback" if pipeline.vector_store.use_fallback else "local_persistent",
        )

        try:
            data = pipeline.vector_store.get_all(include_embeddings=include_embeddings) or {}
        except TypeError:
            data = pipeline.vector_store.get_all() or {}
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        ids = data.get("ids") or []
        embeddings = data.get("embeddings") if include_embeddings else []
        if embeddings is None:
            embeddings = []

        source_stats = {}
        filtered_indices = []
        search_q = (search or "").strip().lower()
        embedding_dimension = None

        for idx, doc_text in enumerate(documents):
            meta = metadatas[idx] if idx < len(metadatas) and isinstance(metadatas[idx], dict) else {}
            src = meta.get("source", "Unknown Document")
            doc_page = meta.get("page")

            entry = source_stats.setdefault(src, {"source": src, "chunks_count": 0, "pages": set()})
            entry["chunks_count"] += 1
            if doc_page is not None:
                entry["pages"].add(doc_page)

            if embedding_dimension is None and idx < len(embeddings) and embeddings[idx] is not None:
                try:
                    embedding_dimension = len(embeddings[idx])
                except TypeError:
                    pass

            if source and source != "all" and src != source:
                continue

            rec_id = ids[idx] if idx < len(ids) else f"chunk_{idx}"
            if search_q:
                haystack = f"{doc_text or ''} {src} {rec_id}".lower()
                if search_q not in haystack:
                    continue

            chunk_idx = meta.get("chunk_index", idx)
            filtered_indices.append((src, chunk_idx if isinstance(chunk_idx, int) else 0, idx))

        filtered_indices.sort(key=lambda item: (item[0], item[1]))

        safe_page_size = max(1, min(page_size, 500))
        total_filtered = len(filtered_indices)
        total_pages = max(1, (total_filtered + safe_page_size - 1) // safe_page_size)
        safe_page = max(1, min(page, total_pages))
        start_idx = (safe_page - 1) * safe_page_size
        end_idx = start_idx + safe_page_size
        page_slice = filtered_indices[start_idx:end_idx]

        records = []
        for _, _, orig_idx in page_slice:
            meta = metadatas[orig_idx] if orig_idx < len(metadatas) and isinstance(metadatas[orig_idx], dict) else {}
            src = meta.get("source", "Unknown Document")
            raw_emb = embeddings[orig_idx] if include_embeddings and orig_idx < len(embeddings) else None
            emb_list = None
            emb_preview = None
            emb_dim = 0
            if raw_emb is not None:
                try:
                    emb_list = [round(float(x), 6) for x in raw_emb]
                    emb_dim = len(emb_list)
                    emb_preview = [round(x, 4) for x in emb_list[:6]]
                except Exception:
                    emb_list = None

            records.append({
                "id": ids[orig_idx] if orig_idx < len(ids) else f"chunk_{orig_idx}",
                "source": src,
                "chunk_index": meta.get("chunk_index", orig_idx),
                "page": meta.get("page"),
                "text": documents[orig_idx] or "",
                "metadata": meta,
                "embedding_dim": emb_dim,
                "embedding_preview": emb_preview,
                "embedding": emb_list,
            })

        sources_summary = [
            {
                "source": s["source"],
                "chunks_count": s["chunks_count"],
                "pages": sorted(s["pages"]) if s["pages"] else [],
            }
            for s in sorted(source_stats.values(), key=lambda x: x["source"].lower())
        ]

        dim_label = f"float32[{embedding_dimension}]" if embedding_dimension else "float32[]"
        schema_fields = [
            {"name": "id", "type": "uuid (string)", "role": "Primary Key"},
            {"name": "embedding", "type": dim_label, "role": "Dense Vector Index"},
            {"name": "document", "type": "text", "role": "Chunk Content"},
            {"name": "metadata.source", "type": "string", "role": "Partition / Table"},
            {"name": "metadata.chunk_index", "type": "integer", "role": "Chunk Order"},
            {"name": "metadata.page", "type": "integer | null", "role": "PDF Page"},
        ]

        return {
            "collection_name": collection_name,
            "connection_mode": connection_mode,
            "embedding_dimension": embedding_dimension,
            "total_chunks": len(documents),
            "total_sources": len(sources_summary),
            "total_filtered": total_filtered,
            "page": safe_page,
            "page_size": safe_page_size,
            "total_pages": total_pages,
            "schema": schema_fields,
            "sources": sources_summary,
            "records": records,
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.delete("/documents/{source_name:path}")
def delete_document_source(request: Request, source_name: str):
    pipeline = request.app.state.pipeline
    if not source_name.strip():
        raise HTTPException(status_code=400, detail="Source name cannot be empty.")
    try:
        deleted_count = pipeline.vector_store.delete_by_source(source_name)
        delete_saved_pdf(source_name)
        supabase_report_store.delete_document(source_name)
        if deleted_count == 0:
            raise HTTPException(status_code=404, detail="Source not found.")
        remaining_count = pipeline.vector_store.get_count()
        benchmark_reset = False
        if remaining_count == 0:
            reset_benchmark_artifacts()
            benchmark_reset = True
        return {
            "status": "success",
            "message": f"Deleted {deleted_count} chunk(s) from {source_name}.",
            "deleted_chunks": deleted_count,
            "source": source_name,
            "remaining_chunks": remaining_count,
            "benchmark_reset": benchmark_reset,
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.get("/documents/{source_name:path}/pdf")
def get_document_pdf(source_name: str):
    """Serve the original uploaded PDF inline for side-by-side viewing."""
    pdf_path = get_pdf_path(source_name)
    if not pdf_path:
        raise HTTPException(
            status_code=404,
            detail=f"Original PDF file not found for '{source_name}'. Re-upload the PDF to enable the PDF viewer.",
        )
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{os.path.basename(pdf_path)}"'},
    )


@router.post("/documents/{source_name:path}/pdf/annotated")
def get_annotated_document_pdf(source_name: str, payload: AnnotatedPdfRequest):
    """Return the uploaded PDF with yellow highlight annotations over retrieved passages."""
    pdf_path = get_pdf_path(source_name)
    if not pdf_path:
        raise HTTPException(
            status_code=404,
            detail=f"Original PDF file not found for '{source_name}'. Re-upload the PDF to enable yellow-highlighted annotations.",
        )
    try:
        highlights = [h.model_dump() for h in (payload.highlights or [])]
        pdf_bytes = annotate_pdf_bytes(pdf_path, highlights, answer_text=payload.answer_text or "")
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="annotated_{os.path.basename(pdf_path)}"'},
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to annotate PDF: {error}")


@router.get("/documents/{source_name:path}/pdf/info")
def get_document_pdf_info(source_name: str):
    """Return page count and dimensions for the custom PDF viewer."""
    pdf_path = get_pdf_path(source_name)
    if not pdf_path:
        raise HTTPException(status_code=404, detail=f"Original PDF not found for '{source_name}'.")
    try:
        return get_pdf_info(pdf_path)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to read PDF info: {error}")


@router.get("/documents/{source_name:path}/pdf/page/{page_number}")
def get_document_pdf_page(source_name: str, page_number: int, zoom: float = 2.0):
    """Render a single PDF page to PNG in memory for the custom minimalist PDF viewer."""
    pdf_path = get_pdf_path(source_name)
    if not pdf_path:
        raise HTTPException(status_code=404, detail=f"Original PDF not found for '{source_name}'.")
    try:
        png_bytes = render_pdf_page_png(pdf_path, page_number, zoom=zoom)
        return Response(content=png_bytes, media_type="image/png")
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to render PDF page: {error}")


@router.post("/documents/{source_name:path}/pdf/highlights")
def get_document_pdf_highlights(source_name: str, payload: AnnotatedPdfRequest):
    """Return normalized start-to-end yellow highlight rectangles per page."""
    pdf_path = get_pdf_path(source_name)
    if not pdf_path:
        raise HTTPException(status_code=404, detail=f"Original PDF not found for '{source_name}'.")
    try:
        highlights = [h.model_dump() for h in (payload.highlights or [])]
        return find_highlight_rects(pdf_path, highlights, answer_text=payload.answer_text or "")
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to locate PDF highlights: {error}")
