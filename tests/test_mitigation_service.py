import unittest
from src.services.mitigator import MitigationService


class TestMitigationService(unittest.TestCase):
    def setUp(self):
        self.service = MitigationService(
            risk_threshold=0.50,
            evidence_threshold=0.45,
        )

    def test_keeps_low_risk_sentences_without_extra_calls(self):
        retrieve_calls = []
        generate_calls = []

        def fake_retrieve(query, top_k=3, source_filter=None):
            retrieve_calls.append(query)
            return []

        def fake_generate(prompt, system_inst):
            generate_calls.append(prompt)
            return ""

        detection = {
            "has_hallucination": False,
            "sentences": [
                {"index": 0, "text": "RAG retrieves external context.", "risk_score": 0.12},
                {"index": 1, "text": "ChromaDB stores vector embeddings.", "risk_score": 0.25},
            ],
        }
        res = self.service.mitigate_answer(
            query="How does RAG work?",
            answer="RAG retrieves external context. ChromaDB stores vector embeddings.",
            detection_result=detection,
            retrieve_fn=fake_retrieve,
            generate_fn=fake_generate,
        )

        self.assertFalse(res["mitigation_applied"])
        self.assertEqual(res["mitigated_answer"], "RAG retrieves external context. ChromaDB stores vector embeddings.")
        self.assertEqual(res["stats"]["kept_count"], 2)
        self.assertEqual(res["stats"]["rewritten_count"], 0)
        self.assertEqual(res["stats"]["abstained_count"], 0)
        self.assertEqual(len(retrieve_calls), 0)
        self.assertEqual(len(generate_calls), 0)

    def test_rewrites_flagged_sentence_when_evidence_supports_it(self):
        def fake_retrieve(query, top_k=3, source_filter=None):
            return [
                {
                    "text": "LLM-Check achieves up to 45x speedup over existing baselines without extra model calls.",
                    "metadata": {"source": "LLM-Check.pdf"},
                    "score": 0.88,
                }
            ]

        def fake_generate(prompt, system_inst):
            return '"LLM-Check achieves up to 45x speedup over existing baselines."'

        detection = {
            "has_hallucination": True,
            "sentences": [
                {"index": 0, "text": "LLM-Check detects hallucinations efficiently.", "risk_score": 0.18},
                {"index": 1, "text": "LLM-Check achieves 999x speedup on Mars.", "risk_score": 0.82},
            ],
        }
        res = self.service.mitigate_answer(
            query="What speedup does LLM-Check offer?",
            answer="LLM-Check detects hallucinations efficiently. LLM-Check achieves 999x speedup on Mars.",
            detection_result=detection,
            retrieve_fn=fake_retrieve,
            generate_fn=fake_generate,
        )

        self.assertTrue(res["mitigation_applied"])
        self.assertEqual(res["stats"]["kept_count"], 1)
        self.assertEqual(res["stats"]["rewritten_count"], 1)
        self.assertEqual(res["stats"]["abstained_count"], 0)
        self.assertIn("45x speedup", res["mitigated_answer"])
        self.assertNotIn("999x", res["mitigated_answer"])

    def test_abstains_when_no_supporting_evidence_found(self):
        def fake_retrieve(query, top_k=3, source_filter=None):
            return [
                {
                    "text": "Unrelated financial report from 2019.",
                    "metadata": {"source": "doc.pdf"},
                    "score": 0.10,
                }
            ]

        def fake_generate(prompt, system_inst):
            return "Should not even be called."

        detection = {
            "has_hallucination": True,
            "sentences": [
                {"index": 0, "text": "RAG retrieves relevant context.", "risk_score": 0.15},
                {"index": 1, "text": "The system costs $500 per month.", "risk_score": 0.78},
            ],
        }
        res = self.service.mitigate_answer(
            query="Explain the system and pricing.",
            answer="RAG retrieves relevant context. The system costs $500 per month.",
            detection_result=detection,
            retrieve_fn=fake_retrieve,
            generate_fn=fake_generate,
        )

        self.assertTrue(res["mitigation_applied"])
        self.assertEqual(res["stats"]["kept_count"], 1)
        self.assertEqual(res["stats"]["abstained_count"], 1)
        self.assertIn("RAG retrieves relevant context.", res["mitigated_answer"])
        self.assertIn(self.service.abstain_text, res["mitigated_answer"])
        self.assertNotIn("$500", res["mitigated_answer"])

    def test_collapses_all_abstained_and_handles_exceptions(self):
        def failing_retrieve(query, top_k=3, source_filter=None):
            raise RuntimeError("Vector store offline")

        def failing_generate(prompt, system_inst):
            raise RuntimeError("LLM offline")

        detection = {
            "has_hallucination": True,
            "sentences": [
                {"index": 0, "text": "Claim one is unsupported.", "risk_score": 0.90},
                {"index": 1, "text": "Claim two is also unsupported.", "risk_score": 0.85},
            ],
        }
        res = self.service.mitigate_answer(
            query="Unsupported query",
            answer="Claim one is unsupported. Claim two is also unsupported.",
            detection_result=detection,
            retrieve_fn=failing_retrieve,
            generate_fn=failing_generate,
        )

        self.assertTrue(res["mitigation_applied"])
        self.assertEqual(res["stats"]["abstained_count"], 2)
        self.assertEqual(res["mitigated_answer"], self.service.abstain_text)


if __name__ == "__main__":
    unittest.main()
