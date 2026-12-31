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
