import os
import shutil
import tempfile
import unittest

from docx import Document

from src.api.routers.ingest import extract_docx_text


class TestDocxIngest(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="hdrs_docx_test_")
        self.docx_path = os.path.join(self.tmp_dir, "sample.docx")

        doc = Document()
        doc.add_heading("HDRS Specification", level=1)
        doc.add_paragraph("HDRS detects hallucinations using entropy, consistency, and grounding.")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Phase"
        table.cell(0, 1).text = "Status"
        table.cell(1, 0).text = "Phase 3"
        table.cell(1, 1).text = "Complete"
        doc.save(self.docx_path)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_extracts_paragraphs_and_tables(self):
        text = extract_docx_text(self.docx_path)
        self.assertIn("HDRS Specification", text)
        self.assertIn("HDRS detects hallucinations using entropy, consistency, and grounding.", text)
        self.assertIn("Phase | Status", text)
        self.assertIn("Phase 3 | Complete", text)


if __name__ == "__main__":
    unittest.main()
