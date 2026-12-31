import os, sys, unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core, qdrant_store
from streamlit.testing.v1 import AppTest


class FailurePageTests(unittest.TestCase):
    def _app(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)

    def test_startup_does_not_connect_to_qdrant(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), \
                mock.patch.object(qdrant_store, "client", side_effect=AssertionError("Qdrant must not connect at startup")):
            at = self._app()
            at.run()
        self.assertEqual(len(at.exception), 0)
        html = "\n".join(m.value for m in at.markdown)
        self.assertNotIn("Memory storage is unavailable", html)
        self.assertTrue(any(t.value == "Consult" for t in at.title))

    def test_persist_without_answer_does_not_connect_to_qdrant(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), \
                mock.patch.object(qdrant_store, "client", side_effect=AssertionError("Qdrant must not connect at startup")):
            at = self._app()
            at.run()
            next(b for b in at.button if b.label == "Persist").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(any("nothing to persist" in i.value for i in at.info))

    def test_retrieve_failure_shows_failure_page(self):
        error = core.StorageUnavailable("query", "collection 'personas': connection lost")
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), \
                mock.patch.object(core, "all_docs", side_effect=error):
            at = self._app()
            at.run()
            next(b for b in at.button if b.label == "Retrieve From DB").click().run()
        self.assertEqual(len(at.exception), 0)
        html = "\n".join(m.value for m in at.markdown)
        self.assertIn("Memory storage is unavailable", html)
        self.assertIn("storage-error-box", html)
        self.assertIn("connection lost", html)
        self.assertIn("Retry", [b.label for b in at.button])

    def test_retrieve_success_populates_personas(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), \
                mock.patch.object(core, "all_docs", return_value=(["profile"], [{"name": "p1"}])), \
                mock.patch.object(core, "find", return_value=[("saved", {"matter": "My matter"})]):
            at = self._app()
            at.run()
            next(b for b in at.button if b.label == "Retrieve From DB").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertIn("p1", at.multiselect[0].options)
        self.assertTrue(any("Retrieved 1 personas" in s.value for s in at.success))


if __name__ == "__main__":
    unittest.main()
