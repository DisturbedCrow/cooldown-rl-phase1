import unittest

from tasks import marker_scan


class MarkerScanTest(unittest.TestCase):
    def test_counts_only_line_initial_markers(self):
        texts = ["#### Explanation:\nwe add\n#### 42", "a => b inline\n=> starts here", "no markers", "x #### y"]
        r = marker_scan.count(texts)
        self.assertEqual(r["documents"], 4)
        self.assertEqual(r["line_starts"]["####"], 2)
        self.assertEqual(r["docs_with_marker"]["####"], 1, "mid-line #### is not a line start")
        self.assertEqual(r["docs_with_marker"]["=>"], 1)
        self.assertEqual(r["docs_per_10k"]["####"], 2500.0)

    def test_committed_samples_scan(self):
        r = marker_scan.count(marker_scan.sample_texts("S", "finemath_4plus"))
        self.assertEqual(r["documents"], 20)


if __name__ == "__main__":
    unittest.main()
