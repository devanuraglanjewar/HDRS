import json
import os

from fastapi import APIRouter, BackgroundTasks, Form, HTTPException, Query
from fastapi.responses import Response

from src.services.benchmark_service import (
    LABELED_DATA_FILE,
    RESULTS_FILE,
    STATUS_FILE,
    delete_scoped_report,
    download_halueval_subset,
    get_status,
    load_scoped_report,
    run_benchmark,
    _generate_source_benchmark_samples,
    _load_source_text,
)
from src.services.supabase_store import supabase_report_store

router = APIRouter(prefix="/api", tags=["benchmark"])


@router.post("/benchmark/generate_samples")
def generate_samples(
    num_samples: int = Form(50),
    source_filter: str = Form(None),
):
    """
    Generate a small set of QA samples for preview without running the full benchmark.
    Returns JSON: { samples: [...] }
    """
    source_filter = (source_filter or "").strip() or None

    try:
        if source_filter:
            source_text = _load_source_text(source_filter)
            if not source_text:
                raise HTTPException(status_code=404, detail=f"No indexed text found for source '{source_filter}'.")
            samples = _generate_source_benchmark_samples(source_filter, source_text, num_samples)
        else:
            samples = download_halueval_subset(num_samples)
        return {"samples": samples}
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Error generating samples: {error}")


@router.post("/benchmark/run")
def trigger_benchmark(
    background_tasks: BackgroundTasks,
    num_samples: int = Form(50),
    model_name: str = Form("auto"),
    source_filter: str = Form(None),
    mitigate: bool = Form(False),
):
    status = get_status()
    if status["status"] == "running":
        return {"status": "already_running", "message": "A benchmark run is already in progress."}

    background_tasks.add_task(
        run_benchmark,
        num_samples=num_samples,
        model_name=model_name,
        source_filter=source_filter,
        mitigate=mitigate,
    )
    scope = source_filter.strip() if source_filter and source_filter.strip() else "HaluEval QA dataset"
    mode_note = " with Phase 3 mitigation" if mitigate else ""
    return {"status": "started", "message": f"Benchmark triggered with {num_samples} samples using {model_name} for {scope}{mode_note}."}


@router.get("/benchmark/status")
def get_benchmark_status():
    return get_status()


@router.get("/benchmark/results")
def get_benchmark_results(source_filter: str = Query(None)):
    selected_source = (source_filter or "").strip() or None

    scoped = load_scoped_report(selected_source)
    if scoped:
        return {
            "available": True,
            "summary": scoped.get("summary", {}),
            "dataset": scoped.get("dataset", []),
            "storage": "local+supabase" if supabase_report_store.configured else "local",
        }

    if not os.path.exists(RESULTS_FILE) or not os.path.exists(LABELED_DATA_FILE):
        cloud_report = supabase_report_store.latest(selected_source)
        if cloud_report:
            return {
                "available": True,
                "summary": cloud_report.get("summary", {}),
                "dataset": cloud_report.get("dataset", []),
                "storage": "supabase",
            }
        return {"available": False, "message": "No benchmark results found. Please run the benchmark first."}

    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            summary = json.load(f)
        with open(LABELED_DATA_FILE, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        if selected_source and summary.get("source_filter") != selected_source:
            cloud_report = supabase_report_store.latest(selected_source)
            if cloud_report:
                return {
                    "available": True,
                    "summary": cloud_report.get("summary", {}),
                    "dataset": cloud_report.get("dataset", []),
                    "storage": "supabase",
                }
        return {"available": True, "summary": summary, "dataset": dataset, "storage": "local+supabase" if supabase_report_store.configured else "local"}
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Error reading benchmark results: {error}")


@router.get("/benchmark/report")
def download_benchmark_report(source_filter: str = Query(None)):
    selected_source = (source_filter or "").strip() or None
    scoped = load_scoped_report(selected_source)
    if scoped:
        summary = scoped.get("summary", {})
        dataset = scoped.get("dataset", [])
        report = {
            "summary": summary,
            "dataset": dataset,
            "selected_source": selected_source,
        }
        filename_scope = selected_source or summary.get("benchmark_scope") or "benchmark"
        filename = f"{filename_scope}_benchmark_report.json".replace(os.sep, "_")
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
        return Response(content=payload, media_type="application/json", headers=headers)

    if not os.path.exists(RESULTS_FILE) or not os.path.exists(LABELED_DATA_FILE):
        raise HTTPException(status_code=404, detail="No benchmark report found. Please run the benchmark first.")

    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            summary = json.load(f)
        with open(LABELED_DATA_FILE, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        if selected_source and summary.get("source_filter") and summary.get("source_filter") != selected_source:
            raise HTTPException(
                status_code=409,
                detail=f"Saved benchmark report belongs to '{summary.get('source_filter')}', not '{selected_source}'.",
            )
        if selected_source and summary.get("mode") != "source_scoped":
            raise HTTPException(status_code=409, detail="Saved benchmark report is not source-scoped.")

        report = {
            "summary": summary,
            "dataset": dataset,
            "selected_source": selected_source,
        }

        filename_scope = selected_source or summary.get("benchmark_scope") or "benchmark"
        filename = f"{filename_scope}_benchmark_report.json".replace(os.sep, "_")
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
        return Response(content=payload, media_type="application/json", headers=headers)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Error creating benchmark report: {error}")


@router.delete("/benchmark/report")
def delete_benchmark_report(source_filter: str = Query(None)):
    selected_source = (source_filter or "").strip() or None
    deleted_scoped = delete_scoped_report(selected_source)

    if not os.path.exists(RESULTS_FILE) or not os.path.exists(LABELED_DATA_FILE):
        deleted_cloud = supabase_report_store.delete_latest(selected_source)
        if deleted_scoped or deleted_cloud:
            return {
                "status": "deleted",
                "message": f"Benchmark report deleted for {selected_source or 'current scope'}.",
            }
        raise HTTPException(status_code=404, detail="No benchmark report found. Please run the benchmark first.")

    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            summary = json.load(f)

        saved_source = summary.get("source_filter")
        matches_global = (
            (selected_source and saved_source == selected_source and summary.get("mode") == "source_scoped")
            or (not selected_source and summary.get("mode") != "source_scoped")
        )

        if not deleted_scoped and not matches_global:
            if selected_source and saved_source and saved_source != selected_source:
                raise HTTPException(
                    status_code=409,
                    detail=f"Saved benchmark report belongs to '{saved_source}', not '{selected_source}'.",
                )
            if selected_source and summary.get("mode") != "source_scoped":
                raise HTTPException(status_code=409, detail="Saved benchmark report is not source-scoped.")
            if selected_source and not saved_source:
                raise HTTPException(status_code=409, detail="Saved benchmark report does not belong to a specific source.")

        if matches_global:
            for path in (RESULTS_FILE, LABELED_DATA_FILE, STATUS_FILE):
                if os.path.exists(path):
                    os.remove(path)

        supabase_report_store.delete_latest(selected_source)

        return {
            "status": "deleted",
            "message": f"Benchmark report deleted for {selected_source or summary.get('benchmark_scope') or 'current scope'}.",
            "deleted_scope": selected_source or summary.get("benchmark_scope"),
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Error deleting benchmark report: {error}")
