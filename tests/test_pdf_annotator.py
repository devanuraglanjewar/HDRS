import os
import shutil
import tempfile
import unittest

import fitz  # PyMuPDF

from src.services.pdf_annotator import annotate_pdf_bytes


class TestPdfAnnotator(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="hdrs_pdf_test_")
        self.pdf_path = os.path.join(self.tmp_dir, "sample.pdf")

        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Page one introduces Retrieval Augmented Generation systems.")
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Page two explains that HDRS fuses entropy, consistency, and grounding.")
        doc.save(self.pdf_path)
        doc.close()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_adds_yellow_highlight_annotation_on_target_page(self):
        highlights = [
            {
                "text": "HDRS fuses entropy, consistency, and grounding.",
                "page_number": 2,
            }
        ]
        annotated_bytes = annotate_pdf_bytes(self.pdf_path, highlights)
        self.assertTrue(len(annotated_bytes) > 0)

        out_doc = fitz.open(stream=annotated_bytes, filetype="pdf")
        try:
            p1_annots = list(out_doc[0].annots() or [])
            p2_annots = list(out_doc[1].annots() or [])
            self.assertEqual(len(p1_annots), 0)
            self.assertGreaterEqual(len(p2_annots), 1)
            stroke = p2_annots[0].colors.get("stroke")
            self.assertIsNotNone(stroke)
            # Yellow highlight has high R, high G, low B
            self.assertGreater(stroke[0], 0.8)
            self.assertGreater(stroke[1], 0.8)
            self.assertLess(stroke[2], 0.3)
        finally:
            out_doc.close()


if __name__ == "__main__":
    unittest.main()
