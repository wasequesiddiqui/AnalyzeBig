import os, sys, unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import qdrant_store
from qdrant_client import models

ENDPOINT = "https://example.cloud.qdrant.io"
API_KEY = "jwt-secret-123"
ENV = {"QDRANT_ENDPOINT": ENDPOINT, "QDRANT_API_KEY": API_KEY}


def _live_settings():
    try:
        return qdrant_store.settings()
    except qdrant_store.StorageUnavailable:
        return None


class QdrantConnectionTests(unittest.TestCase):
    def setUp(self):
        qdrant_store.clear_cache()

    def tearDown(self):
        qdrant_store.clear_cache()

    def test_settings_accept_qdrant_and_legacy_names(self):
        cases = [
            {"QDRANT_ENDPOINT": ENDPOINT, "QDRANT_API_KEY": API_KEY},
            {"QDRANT_CLUSTER_EP": ENDPOINT + "/", "QDRANT_API_KEY": API_KEY},
            {"QUADRANT_CLUSTER_EP": ENDPOINT + "/", "QUADRANT_API_KEY": "legacy-key"},
        ]
        for env in cases:
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(qdrant_store.settings(),
                                 (ENDPOINT, list(env.values())[1], "legal_council_decision_repo"))

    def test_missing_credentials_are_a_connect_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(qdrant_store.StorageUnavailable) as caught:
                qdrant_store.settings()
        self.assertEqual(caught.exception.stage, "connect")

    def test_client_enables_cloud_inference(self):
        sdk = mock.Mock()
        with mock.patch.dict(os.environ, ENV, clear=True), \
                mock.patch.object(qdrant_store, "_sdk", return_value=(sdk.QdrantClient, models)):
            qdrant_store.client()
        kwargs = sdk.QdrantClient.call_args.kwargs
        self.assertEqual(kwargs["url"], ENDPOINT)
        self.assertEqual(kwargs["api_key"], API_KEY)
        self.assertTrue(kwargs["cloud_inference"])

    def test_connect_failure_scrubs_the_key(self):
        sdk = mock.Mock()
        sdk.QdrantClient.side_effect = RuntimeError(f"401 for {API_KEY}")
        with mock.patch.dict(os.environ, ENV, clear=True), \
                mock.patch.object(qdrant_store, "_sdk", return_value=(sdk.QdrantClient, models)):
            with self.assertRaises(qdrant_store.StorageUnavailable) as caught:
                qdrant_store.client()
        self.assertEqual(caught.exception.stage, "connect")
        self.assertNotIn(API_KEY, caught.exception.detail)
        self.assertIn("[QDRANT_API_KEY]", caught.exception.detail)

    def test_import_failure_is_reported(self):
        with mock.patch.dict(sys.modules, {"qdrant_client": None}):
            with self.assertRaises(qdrant_store.StorageUnavailable) as caught:
                qdrant_store._sdk()
        self.assertEqual(caught.exception.stage, "import")


class QdrantCollectionSetupTests(unittest.TestCase):
    def _collection(self, dense_size=384, sparse=True, schema=None, exists=False):
        collection = mock.Mock()
        collection.collection_exists.return_value = exists
        info = mock.Mock()
        info.config.params.vectors = {"dense": mock.Mock(size=dense_size)} if dense_size else {}
        info.config.params.sparse_vectors = {"sparse": mock.Mock()} if sparse else {}
        info.payload_schema = schema or {}
        collection.get_collection.return_value = info
        return collection

    def _patch(self, collection):
        return [mock.patch.dict(os.environ, ENV, clear=True),
                mock.patch.object(qdrant_store, "client", return_value=collection),
                mock.patch.object(qdrant_store, "_sdk", return_value=(mock.Mock(), models))]

    def test_creates_collection_and_payload_indexes(self):
        collection = self._collection()
        patches = self._patch(collection)
        with patches[0], patches[1], patches[2]:
            qdrant_store.ensure_collection()
        created = collection.create_collection.call_args.kwargs
        dense = created["vectors_config"]["dense"]
        sparse = created["sparse_vectors_config"]["sparse"]
        self.assertEqual(dense.size, qdrant_store.DENSE_SIZE)
        self.assertEqual(dense.distance, models.Distance.COSINE)
        self.assertEqual(sparse.modifier, models.Modifier.IDF)
        self.assertTrue(sparse.index.on_disk)
        self.assertTrue(created["on_disk_payload"])
        indexed = [call.args[1] for call in collection.create_payload_index.call_args_list]
        self.assertEqual(indexed, list(qdrant_store.PAYLOAD_INDEXES))

    def test_existing_indexes_are_not_recreated(self):
        collection = self._collection(exists=True, schema={field: mock.Mock() for field in qdrant_store.PAYLOAD_INDEXES})
        patches = self._patch(collection)
        with patches[0], patches[1], patches[2]:
            qdrant_store.ensure_collection()
        collection.create_collection.assert_not_called()
        collection.create_payload_index.assert_not_called()

    def test_dimension_mismatch_is_reported(self):
        collection = self._collection(dense_size=512, exists=True)
        patches = self._patch(collection)
        with patches[0], patches[1], patches[2]:
            with self.assertRaises(qdrant_store.StorageUnavailable) as caught:
                qdrant_store.ensure_collection()
        self.assertEqual(caught.exception.stage, "collection")
        self.assertIn("size 512", caught.exception.detail)
        self.assertIn("expected 384", caught.exception.detail)

    def test_old_vector_names_are_reported(self):
        collection = mock.Mock()
        collection.collection_exists.return_value = True
        info = mock.Mock()
        info.config.params.vectors = {"keyword_search_vector": mock.Mock(size=512)}
        info.config.params.sparse_vectors = {"case_vector_name": mock.Mock()}
        info.payload_schema = {}
        collection.get_collection.return_value = info
        patches = self._patch(collection)
        with patches[0], patches[1], patches[2]:
            with self.assertRaises(qdrant_store.StorageUnavailable) as caught:
                qdrant_store.ensure_collection()
        self.assertIn("no dense vector 'dense'", caught.exception.detail)
        self.assertIn("no sparse vector 'sparse'", caught.exception.detail)

    def test_recreate_refuses_while_points_exist(self):
        collection = self._collection(exists=True)
        collection.count.return_value = mock.Mock(count=3)
        patches = self._patch(collection)
        with patches[0], patches[1], patches[2]:
            with self.assertRaises(qdrant_store.StorageUnavailable) as caught:
                qdrant_store.ensure_collection(recreate=True)
        self.assertEqual(caught.exception.stage, "collection")
        collection.delete_collection.assert_not_called()

    def test_recreate_drops_an_empty_collection(self):
        collection = self._collection(exists=True)
        collection.count.return_value = mock.Mock(count=0)
        patches = self._patch(collection)
        with patches[0], patches[1], patches[2]:
            qdrant_store.ensure_collection(recreate=True)
        collection.delete_collection.assert_called_once_with("legal_council_decision_repo")
        collection.create_collection.assert_called_once()


class QdrantSearchTests(unittest.TestCase):
    def _patched(self, collection):
        return mock.patch.dict(os.environ, ENV, clear=True), \
            mock.patch.object(qdrant_store, "client", return_value=collection), \
            mock.patch.object(qdrant_store, "_sdk", return_value=(mock.Mock(), models)), \
            mock.patch.object(qdrant_store, "_ready", return_value=True)

    def test_hybrid_search_sends_dense_and_sparse_prefetch_with_filters(self):
        response = {"result": {"points": [{"payload": {"text": "order", "store": "news", "mode": "RERA"}, "score": 0.4}]}}
        with mock.patch.dict(os.environ, ENV, clear=True), \
                mock.patch.object(qdrant_store, "_rest", return_value=response) as rest:
            hits = qdrant_store.hybrid_search("possession delay", {"store": "news", "mode": "RERA"}, limit=3)
        stage, method, path, body = rest.call_args.args
        self.assertEqual((stage, method, path),
                         ("query", "POST", "/collections/legal_council_decision_repo/points/query"))
        self.assertEqual([p["using"] for p in body["prefetch"]], ["dense", "sparse"])
        self.assertEqual(body["prefetch"][0]["query"]["model"], qdrant_store.dense_model())
        self.assertEqual(body["prefetch"][1]["query"]["model"], qdrant_store.SPARSE_MODEL)
        self.assertEqual(body["query"], {"fusion": "rrf"})
        self.assertEqual([m["key"] for m in body["filter"]["must"]], ["store", "mode"])
        self.assertEqual(body["limit"], 3)
        self.assertEqual(hits, [({"text": "order", "store": "news", "mode": "RERA"}, 0.4)])

    def test_find_strips_internal_payload_fields(self):
        payload = {"text": "delay refund", "store": "advice", "key": "abc", "matter": "m1", "kind": "advice"}
        a, b, c, d = self._patched(mock.Mock())
        with a, b, c, d, mock.patch.object(qdrant_store, "hybrid_search", return_value=[(payload, 0.9)]) as search:
            rows = qdrant_store.find("advice", "delay", 2, {"matter": "m1"})
        self.assertEqual(rows, [("delay refund", {"matter": "m1", "kind": "advice"})])
        search.assert_called_once_with("delay", {"store": "advice", "matter": "m1"}, 2)

    def test_inference_http_failure_is_a_query_error(self):
        a, b, c, d = self._patched(mock.Mock())
        with a, b, c, d, mock.patch("httpx.request", return_value=mock.Mock(status_code=500, text="model unavailable")):
            with self.assertRaises(qdrant_store.StorageUnavailable) as caught:
                qdrant_store.find("news", "possession")
        self.assertEqual(caught.exception.stage, "query")
        self.assertIn("HTTP 500", caught.exception.detail)

    def test_save_chunks_and_reuses_point_ids(self):
        a, b, c, d = self._patched(mock.Mock())
        with a, b, c, d, mock.patch.object(qdrant_store, "_rest") as rest:
            qdrant_store.save("advice", "x" * 1600, {"matter": "m1", "kind": "context"}, size=900)
            first = [point["id"] for point in rest.call_args.args[3]["points"]]
            qdrant_store.save("advice", "x" * 1600, {"matter": "m1", "kind": "context"}, size=900)
            second = [point["id"] for point in rest.call_args.args[3]["points"]]
        self.assertEqual(rest.call_args.args[1:3], ("PUT", "/collections/legal_council_decision_repo/points"))
        points = rest.call_args.args[3]["points"]
        self.assertEqual(len(points), 2)
        self.assertEqual(first, second)
        self.assertEqual(points[0]["payload"]["store"], "advice")
        self.assertEqual(points[0]["payload"]["kind"], "context")
        self.assertEqual(points[0]["vector"]["dense"]["model"], qdrant_store.dense_model())
        self.assertEqual(points[0]["vector"]["sparse"]["model"], qdrant_store.SPARSE_MODEL)

    def test_upsert_personas_and_all_docs(self):
        profile = {"text": "profile", "store": "personas", "key": "x", "name": "x"}
        collection = mock.Mock()
        collection.scroll.return_value = ([mock.Mock(payload=profile)], None)
        a, b, c, d = self._patched(collection)
        with a, b, c, d, mock.patch.object(qdrant_store, "_rest") as rest:
            qdrant_store.upsert("personas", ids=["x"], documents=["profile"], metadatas=[{"name": "x"}])
            documents, metadatas = qdrant_store.all_docs("personas")
        point = rest.call_args.args[3]["points"][0]
        self.assertEqual(point["payload"]["name"], "x")
        self.assertEqual(point["payload"]["store"], "personas")
        self.assertEqual(documents, ["profile"])
        self.assertEqual(metadatas, [{"name": "x"}])

    def test_delete_by_where_and_by_id(self):
        collection = mock.Mock()
        a, b, c, d = self._patched(collection)
        with a, b, c, d:
            qdrant_store.delete("cases", where={"persona": "x"})
            by_filter = collection.delete.call_args.kwargs["points_selector"]
            qdrant_store.delete("personas", ids=["x"])
            by_id = collection.delete.call_args.kwargs["points_selector"]
        self.assertEqual([c.key for c in by_filter.filter.must], ["store", "persona"])
        self.assertEqual(len(by_id.points), 1)
        self.assertEqual(by_id.points[0], qdrant_store._point_id("personas", "x"))

    def test_write_failure_is_a_write_error(self):
        a, b, c, d = self._patched(mock.Mock())
        with a, b, c, d, mock.patch("httpx.request", return_value=mock.Mock(status_code=503, text="disk full")):
            with self.assertRaises(qdrant_store.StorageUnavailable) as caught:
                qdrant_store.save("advice", "hello", {"kind": "advice"})
        self.assertEqual(caught.exception.stage, "write")

    def test_health_returns_none_or_the_error(self):
        collection = mock.Mock()
        collection.count.return_value = mock.Mock(count=2)
        a, b, c, d = self._patched(collection)
        with a, b, c, d:
            self.assertIsNone(qdrant_store.health())
            collection.count.side_effect = RuntimeError("lost connection")
            error = qdrant_store.health()
        self.assertIsInstance(error, qdrant_store.StorageUnavailable)
        self.assertEqual(error.stage, "health")


@unittest.skipUnless(_live_settings(), "QDRANT_CLUSTER_EP / QDRANT_API_KEY not set")
class QdrantLiveTests(unittest.TestCase):
    def test_collection_settings_match_the_code(self):
        info = qdrant_store.report()
        self.assertEqual(info["dense"]["name"], qdrant_store.DENSE)
        self.assertEqual(info["dense"]["size"], qdrant_store.DENSE_SIZE)
        self.assertEqual(info["dense"]["distance"], "Cosine")
        self.assertTrue(info["sparse"]["present"])
        self.assertEqual(info["sparse"]["modifier"], "idf")
        self.assertEqual(sorted(qdrant_store.PAYLOAD_INDEXES), info["payload_indexes"])
        self.assertIsNone(qdrant_store.health())

    def test_round_trip_on_a_temporary_collection(self):
        name = "tmp_counsel_verify"
        with mock.patch.dict(os.environ, {"QDRANT_COLLECTION": name}):
            qdrant_store.clear_cache()
            collection = qdrant_store.client()
            try:
                if collection.collection_exists(name):
                    collection.delete_collection(name)
                qdrant_store.ensure_collection()
                qdrant_store.save("advice", "possession delay refund test", {"matter": "t1", "kind": "advice"})
                rows = qdrant_store.find("advice", "possession delay", 3, {"matter": "t1"})
                self.assertTrue(rows)
                self.assertIn("possession delay", rows[0][0])
                documents, _ = qdrant_store.all_docs("advice")
                self.assertEqual(len(documents), 1)
                qdrant_store.delete("advice", where={"matter": "t1"})
                self.assertEqual(qdrant_store.all_docs("advice")[0], [])
            finally:
                if collection.collection_exists(name):
                    collection.delete_collection(name)
                qdrant_store.clear_cache()


if __name__ == "__main__":
    unittest.main(verbosity=2)
