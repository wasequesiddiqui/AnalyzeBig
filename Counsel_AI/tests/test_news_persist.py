import json, os, sys, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents, core


class NewsPersistTests(unittest.TestCase):
    def test_research_news_returns_items_without_saving(self):
        class FakeTavily:
            def __init__(self, api_key=None):
                pass

            def search(self, **kwargs):
                return {"results": [{"url": "https://example.com/a", "title": "RERA order", "score": 0.9,
                                     "published_date": "2026-01-01", "raw_content": "Court held ..."}]}

        extract = json.dumps({"items": [{"url": "https://example.com/a", "court": "High Court",
                                         "decision_date": "2026-01-01", "issue": "delay",
                                         "outcome": "refund", "reasoning": "reason"}]})
        with mock.patch.object(agents, "TavilyClient", FakeTavily), \
                mock.patch.object(agents, "parallel", return_value=[("Decision extractor 1", extract)]), \
                mock.patch.object(agents, "run", return_value="brief"), \
                mock.patch.object(core, "save") as save_mock, \
                mock.patch.dict(os.environ, {"TAVILY_API_KEY": "key"}):
            count, items, brief = agents.research_news("possession delay", "model")
        self.assertEqual(count, 1)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "RERA order")
        self.assertEqual(brief, "brief")
        save_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
