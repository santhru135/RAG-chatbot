import unittest

from ragchat.errors import ExtractionError, FileValidationError
from ragchat.ingestion import load_document
from tests.helpers import make_csv, make_docx, make_pdf


class PdfTests(unittest.TestCase):
    def test_pages_keep_numbers(self):
        data = make_pdf(["First page has the refund policy details.",
                         "Second page covers shipping and delivery times."])
        doc = load_document("policy.pdf", data)
        self.assertEqual(doc.kind, "pdf")
        self.assertEqual([p.number for p in doc.pages], [1, 2])
        self.assertIn("refund", doc.pages[0].text)
        self.assertIn("shipping", doc.pages[1].text)

    def test_blank_page_skipped_but_numbering_preserved(self):
        data = make_pdf(["Page one contains real searchable text.", "",
                         "Page three also contains real searchable text."])
        doc = load_document("x.pdf", data)
        self.assertEqual([p.number for p in doc.pages], [1, 3])
        self.assertTrue(any("no extractable text" in w for w in doc.warnings))

    def test_fully_blank_pdf_raises_extraction_error(self):
        with self.assertRaises(ExtractionError) as ctx:
            load_document("scan.pdf", make_pdf(["", ""]))
        self.assertIn("OCR", ctx.exception.user_message)

    def test_page_limit_enforced(self):
        data = make_pdf([f"Page number {i} with enough text." for i in range(5)])
        with self.assertRaises(FileValidationError):
            load_document("big.pdf", data, max_pdf_pages=3)

    def test_corrupt_pdf_is_a_validation_error_not_a_crash(self):
        with self.assertRaises(FileValidationError):
            load_document("bad.pdf", b"%PDF-1.4 this is not really a pdf at all" * 5)


class DocxTests(unittest.TestCase):
    def test_headings_become_sections_and_tables_are_included(self):
        data = make_docx([
            ("h", "Pricing"),
            ("p", "Our plans are listed below."),
            ("table", [["Plan", "Price"], ["Starter", "$29"], ["Team", "$99"]]),
            ("h", "Refunds"),
            ("p", "Refunds are possible within 14 days."),
        ])
        doc = load_document("faq.docx", data)
        labels = [p.label for p in doc.pages]
        self.assertIn("Section: Pricing", labels)
        self.assertIn("Section: Refunds", labels)
        pricing = next(p for p in doc.pages if p.label == "Section: Pricing")
        self.assertIn("Starter | $29", pricing.text)
        self.assertIn("Team | $99", pricing.text)
        self.assertTrue(all(p.number is None for p in doc.pages))

    def test_fake_docx_rejected(self):
        with self.assertRaises(FileValidationError):
            load_document("fake.docx", b"just some text, not a zip")


class TextAndCsvTests(unittest.TestCase):
    def test_txt_encoding_fallback(self):
        doc = load_document("n.txt", "Café résumé naïve".encode("cp1252"))
        self.assertIn("Café", doc.pages[0].text)

    def test_markdown_sections(self):
        doc = load_document("r.md", b"# Intro\nhello world\n## Details\nmore text here")
        self.assertEqual([p.label for p in doc.pages], ["Section: Intro", "Section: Details"])

    def test_csv_rows_grouped_with_row_ranges_and_column_names(self):
        rows = [["region", "units"]] + [[f"R{i}", str(i * 10)] for i in range(1, 31)]
        doc = load_document("s.csv", make_csv(rows), csv_target_chars=200)
        self.assertGreater(len(doc.pages), 1)
        self.assertEqual(doc.pages[0].label.split()[0], "rows")
        self.assertIn("region: R1 | units: 10", doc.pages[0].text)
        # every row appears exactly once across groups
        joined = "\n".join(p.text for p in doc.pages)
        self.assertEqual(joined.count("region: R"), 30)

    def test_csv_semicolon_delimiter_sniffed(self):
        doc = load_document("e.csv", b"name;city\nAnu;Chennai\nRavi;Madurai\n")
        self.assertIn("name: Anu | city: Chennai", doc.pages[0].text)

    def test_empty_csv_has_no_text(self):
        with self.assertRaises((ExtractionError, FileValidationError)):
            load_document("e.csv", b"a,b\n")


class ValidationTests(unittest.TestCase):
    def test_unsupported_extension(self):
        with self.assertRaises(FileValidationError):
            load_document("evil.exe", b"MZ....")

    def test_empty_file(self):
        with self.assertRaises(FileValidationError):
            load_document("a.txt", b"")

    def test_size_limit(self):
        with self.assertRaises(FileValidationError):
            load_document("a.txt", b"x" * 2048, max_bytes=1024)

    def test_binary_masquerading_as_text(self):
        with self.assertRaises(FileValidationError):
            load_document("a.txt", b"abc\x00\x01\x02binary")

    def test_path_traversal_in_name_is_neutralised(self):
        doc = load_document("../../etc/<b>passwd</b>.txt", b"some harmless readable text")
        self.assertNotIn("/", doc.name)
        self.assertNotIn("..", doc.name)

    def test_same_bytes_same_doc_id(self):
        a = load_document("a.txt", b"identical content here")
        b = load_document("b.txt", b"identical content here")
        self.assertEqual(a.doc_id, b.doc_id)


if __name__ == "__main__":
    unittest.main()
