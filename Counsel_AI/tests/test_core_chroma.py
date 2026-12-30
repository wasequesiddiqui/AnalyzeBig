import os, sys, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core


class CoreChromaFailureTests(unittest.TestCase):
    def setUp(self):
        core.db.clear()

    def tearDown(self):
        core.db.clear()

    def _patched_db(self, collection):
        fake_db = mock.Mock()
        fake_db.get_or_create_collection.return_value = collection
        return mock.patch.object(core, "db", return_value=fake_db)

    def test_import_failure_is_reported_as_chroma_unavailable(self):
        with mock.patch.dict(sys.modules, {"chromadb": None}):
            with self.assertRaises(core.ChromaUnavailable) as caught:
                core.db()
        self.assertEqual(caught.exception.stage, "import")

    def test_local_connect_failure(self):
        fake = mock.Mock()
        fake.PersistentClient.side_effect = RuntimeError("cannot open chroma_db")
        with mock.patch.dict(os.environ, {"CHROMA_API_KEY": ""}), \
                mock.patch.dict(sys.modules, {"chromadb": fake}):
            with self.assertRaises(core.ChromaUnavailable) as caught:
                core.db()
        self.assertEqual(caught.exception.stage, "connect")
        self.assertIn("cannot open chroma_db", caught.exception.detail)
        self.assertIn("local Chroma database", caught.exception.detail)

    def test_cloud_connect_failure_scrubs_key(self):
        fake = mock.Mock()
        fake.CloudClient.side_effect = RuntimeError("rejected key sk-secret-123")
        env = {"CHROMA_API_KEY": "sk-secret-123", "CHROMA_TENANT": "t", "CHROMA_DATABASE": "d"}
        with mock.patch.dict(os.environ, env), mock.patch.dict(sys.modules, {"chromadb": fake}):
            with self.assertRaises(core.ChromaUnavailable) as caught:
                core.db()
        self.assertEqual(caught.exception.stage, "connect")
        self.assertNotIn("sk-secret-123", caught.exception.detail)
        self.assertIn("[CHROMA_API_KEY]", caught.exception.detail)

    def test_collection_failure(self):
        fake_db = mock.Mock()
        fake_db.get_or_create_collection.side_effect = RuntimeError("corrupt store")
        with mock.patch.object(core, "db", return_value=fake_db):
            with self.assertRaises(core.ChromaUnavailable) as caught:
                core.col("personas")
        self.assertEqual(caught.exception.stage, "collection")
        self.assertIn("corrupt store", caught.exception.detail)

    def test_find_failure(self):
        collection = mock.Mock()
        collection.query.side_effect = RuntimeError("embedding model unavailable")
        with self._patched_db(collection):
            with self.assertRaises(core.ChromaUnavailable) as caught:
                core.find("news", "possession")
        self.assertEqual(caught.exception.stage, "query")

    def test_save_failure(self):
        collection = mock.Mock()
        collection.upsert.side_effect = RuntimeError("disk full")
        with self._patched_db(collection):
            with self.assertRaises(core.ChromaUnavailable) as caught:
                core.save("advice", "text", {"kind": "advice"})
        self.assertEqual(caught.exception.stage, "write")

    def test_delete_and_all_docs_failures(self):
        collection = mock.Mock()
        collection.delete.side_effect = RuntimeError("read only")
        collection.get.side_effect = RuntimeError("connection lost")
        with self._patched_db(collection):
            with self.assertRaises(core.ChromaUnavailable) as caught:
                core.delete("cases", where={"persona": "x"})
            self.assertEqual(caught.exception.stage, "write")
            with self.assertRaises(core.ChromaUnavailable) as caught:
                core.all_docs("personas")
            self.assertEqual(caught.exception.stage, "query")

    def test_health_returns_usable_or_error(self):
        collection = mock.Mock()
        collection.count.return_value = 2
        with self._patched_db(collection):
            self.assertIsNone(core.health())
        collection.count.side_effect = RuntimeError("lost connection")
        with self._patched_db(collection):
            error = core.health()
        self.assertIsInstance(error, core.ChromaUnavailable)
        self.assertEqual(error.stage, "health")

    def test_success_path_unchanged(self):
        collection = mock.Mock()
        collection.query.return_value = {"documents": [["a"]], "metadatas": [[{"m": 1}]]}
        collection.get.return_value = {"documents": ["profile"], "metadatas": [{"name": "x"}]}
        with self._patched_db(collection):
            core.save("advice", "hello", {"kind": "advice"})
            core.upsert("personas", ids=["x"], documents=["profile"], metadatas=[{"name": "x"}])
            self.assertEqual(core.find("advice", "hello"), [("a", {"m": 1})])
            self.assertEqual(core.all_docs("personas"), (["profile"], [{"name": "x"}]))
            core.delete("cases", where={"persona": "x"})
        self.assertEqual(collection.upsert.call_count, 2)
        collection.delete.assert_called_once_with(where={"persona": "x"})


if __name__ == "__main__":
    unittest.main()
