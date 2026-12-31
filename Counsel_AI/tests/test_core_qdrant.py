import os, sys, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core, qdrant_store


class CoreStorageTests(unittest.TestCase):
    def test_core_uses_the_qdrant_store(self):
        self.assertIs(core.StorageUnavailable, qdrant_store.StorageUnavailable)
        for name in ("find", "all_docs", "upsert", "delete", "health", "clear_cache"):
            self.assertIs(getattr(core, name), getattr(qdrant_store, name))

    def test_save_redacts_identifiers_before_storage(self):
        with mock.patch.object(qdrant_store, "save") as save:
            core.save("advice", "PAN ABCDE1234F, email a@b.com", {"kind": "advice"})
        text, meta = save.call_args.args[1], save.call_args.args[2]
        self.assertIn("[PAN]", text)
        self.assertIn("[EMAIL]", text)
        self.assertNotIn("ABCDE1234F", text)
        self.assertEqual(meta, {"kind": "advice"})

    def test_error_detail_scrubs_the_qdrant_key(self):
        with mock.patch.dict(os.environ, {"QDRANT_API_KEY": "jwt-secret-123"}):
            detail = core.clean_detail("401 for jwt-secret-123")
        self.assertNotIn("jwt-secret-123", detail)
        self.assertIn("[QDRANT_API_KEY]", detail)


if __name__ == "__main__":
    unittest.main()
