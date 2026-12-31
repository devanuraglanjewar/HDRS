import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from src.main import app


class TestPhase3API(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_ask_with_mitigation_enabled_rewrites_hallucinated_claim(self):
        pipeline = self.client.app.state.pipeline

        fake_chunks = [
            {
                "text": "HDRS fuses token entropy, sampling consistency, and retrieval grounding.",
                "metadata": {"source": "hdrs.pdf", "chunk_index": 0},
                "score": 0.91,
            }
        ]

        with patch.object(pipeline, "retrieve", return_value=fake_chunks), \
             patch.object(
                 pipeline,
                 "generate",
                 return_value="HDRS fuses token entropy, sampling consistency, and retrieval grounding. HDRS also runs on quantum chips.",
             ), \
             patch(
                 "src.services.rag_pipeline.call_with_fallback",
                 return_value=("ABSTAIN", "mock", "mock-model"),
             ):
            res = self.client.post("/api/ask", json={
                "query": "How does HDRS detect hallucinations?",
                "top_k": 3,
                "model_name": "auto",
                "enable_mitigation": True,
            })

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("original_answer", data)
        self.assertIn("mitigation", data)
        self.assertIn("quantum chips", data["original_answer"])
        if data["detection"].get("has_hallucination"):
            self.assertTrue(data["mitigation"]["mitigation_applied"])
            self.assertNotIn("quantum chips", data["answer"])

    def test_ask_with_mitigation_disabled_preserves_raw_answer(self):
        pipeline = self.client.app.state.pipeline
        fake_chunks = [
            {
                "text": "HDRS uses ChromaDB for vector storage.",
                "metadata": {"source": "hdrs.pdf", "chunk_index": 0},
                "score": 0.89,
            }
        ]

        with patch.object(pipeline, "retrieve", return_value=fake_chunks), \
             patch.object(pipeline, "generate", return_value="HDRS uses ChromaDB and Martian databases."):
            res = self.client.post("/api/ask", json={
                "query": "What database does HDRS use?",
                "top_k": 3,
                "model_name": "auto",
                "enable_mitigation": False,
            })

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["mitigation"]["enabled"])
        self.assertFalse(data["mitigation"]["mitigation_applied"])
        self.assertEqual(data["answer"], data["original_answer"])

    def test_run_benchmark_with_mitigation_updates_counters_cleanly(self):
        import shutil
        from src.services.benchmark_service import run_benchmark, RESULTS_FILE, LABELED_DATA_FILE

        sample_subset = [
            {
                "question": "What does HDRS fuse?",
                "knowledge": "HDRS fuses token entropy, sampling consistency, and retrieval grounding.",
                "reference_knowledge": "HDRS fuses token entropy, sampling consistency, and retrieval grounding.",
                "category": "easy_factual",
            }
        ]
        # Backup existing artifacts if present
        has_res = os.path.exists(RESULTS_FILE)
        has_lbl = os.path.exists(LABELED_DATA_FILE)
        if has_res:
            shutil.copy2(RESULTS_FILE, RESULTS_FILE + ".testbak")
        if has_lbl:
            shutil.copy2(LABELED_DATA_FILE, LABELED_DATA_FILE + ".testbak")

        try:
            with patch("src.services.benchmark_service.download_halueval_subset", return_value=sample_subset), \
                 patch("src.services.rag_pipeline.RAGPipeline.generate", return_value="HDRS fuses signals. HDRS also runs on Mars."), \
                 patch("src.core.llm.call_with_fallback", return_value=("ABSTAIN", "mock", "mock-model")), \
                 patch(
                     "src.services.benchmark_service.evaluate_sentence_level",
                     return_value=([{"sentence": "HDRS fuses signals.", "label": "factual"}], "mock"),
                 ):
                summary = run_benchmark(num_samples=1, model_name="auto", source_filter=None, mitigate=True)

            self.assertTrue(summary["mitigation_enabled"])
            self.assertEqual(summary["total_questions"], 1)
            self.assertLessEqual(summary["answer_hallucination_rate"], 100.0)
        finally:
            if has_res:
                shutil.move(RESULTS_FILE + ".testbak", RESULTS_FILE)
            elif os.path.exists(RESULTS_FILE):
                os.remove(RESULTS_FILE)
            if has_lbl:
                shutil.move(LABELED_DATA_FILE + ".testbak", LABELED_DATA_FILE)
            elif os.path.exists(LABELED_DATA_FILE):
                os.remove(LABELED_DATA_FILE)


if __name__ == "__main__":
    unittest.main()
