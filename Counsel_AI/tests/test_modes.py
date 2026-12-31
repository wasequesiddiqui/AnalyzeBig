import os, sys, unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agents, core, prompts, qdrant_store
from streamlit.testing.v1 import AppTest


class ModePromptTests(unittest.TestCase):
    def test_both_modes_have_system_prompts_and_task_templates(self):
        self.assertEqual(set(prompts.SYSTEM_BY_MODE), {"RERA", "Non-RERA"})
        for mode in ("RERA", "Non-RERA"):
            self.assertIn("Never invent citations", prompts.SYSTEM_BY_MODE[mode])
            self.assertTrue(prompts.SYSTEM_BY_MODE[mode])
        self.assertIn("RERA Act, 2016", prompts.SYSTEM_BY_MODE["RERA"])
        self.assertIn("outside RERA and MahaRERA", prompts.SYSTEM_BY_MODE["Non-RERA"])
        self.assertIn("Do not apply RERA", prompts.SYSTEM_BY_MODE["Non-RERA"])
        self.assertEqual(set(prompts.TASK_MODES_BY_MODE["RERA"]), set(prompts.TASK_MODES_BY_MODE["Non-RERA"]))
        self.assertNotEqual(prompts.TASK_MODES_BY_MODE["RERA"]["Case assessment"],
                            prompts.TASK_MODES_BY_MODE["Non-RERA"]["Case assessment"])
        self.assertIn("RERA", prompts.TASK_MODES_BY_MODE["Non-RERA"]["Case assessment"])
        self.assertNotIn("MahaRERA", prompts.TASK_MODES_BY_MODE["Non-RERA"]["Case assessment"])


class ModeAgentTests(unittest.TestCase):
    def test_roles_are_mode_specific(self):
        self.assertIn("RERA specialist", agents.ROSTERS["RERA"])
        self.assertNotIn("RERA specialist", agents.ROSTERS["Non-RERA"])
        self.assertIn("Contract and commercial specialist", agents.ROSTERS["Non-RERA"])
        for mode, roster in agents.ROSTERS.items():
            for role in agents.FALLBACK_ROLES[mode]:
                self.assertIn(role, roster)

    def test_plan_falls_back_to_mode_roles_and_system(self):
        with mock.patch.object(agents, "run", return_value="not json") as run_mock:
            tasks = agents.plan("question", "context", "model", "Non-RERA")
        self.assertEqual(run_mock.call_args.args[3], prompts.SYSTEM_BY_MODE["Non-RERA"])
        self.assertTrue(set(tasks) <= set(agents.ROSTERS["Non-RERA"]))
        self.assertNotIn("RERA specialist", tasks)

    def test_consult_passes_mode_system_to_all_agents(self):
        captured = {}

        def fake_plan(question, context, model, legal_mode):
            captured["plan_mode"] = legal_mode
            return {"Contract and commercial specialist": "analyse the contract"}

        def fake_parallel(jobs, model, system):
            captured["parallel_system"] = system
            return [(role, "notes") for role, _ in jobs]

        def fake_run(role, prompt, model, system):
            captured.setdefault("run_systems", []).append(system)
            return "result"

        with mock.patch.object(agents, "plan", side_effect=fake_plan), \
                mock.patch.object(agents, "parallel", side_effect=fake_parallel), \
                mock.patch.object(agents, "run", side_effect=fake_run):
            answers, notes = agents.consult("question", "context", "document", "task", {}, "model",
                                            lambda message: None, legal_mode="Non-RERA")
        self.assertEqual(captured["plan_mode"], "Non-RERA")
        self.assertEqual(captured["parallel_system"], prompts.SYSTEM_BY_MODE["Non-RERA"])
        self.assertTrue(captured["run_systems"])
        self.assertTrue(all(system == prompts.SYSTEM_BY_MODE["Non-RERA"] for system in captured["run_systems"]))
        self.assertEqual(answers, [("Analysis", "result")])

    def test_news_angles_follow_mode(self):
        class FakeTavily:
            queries = []

            def __init__(self, api_key=None):
                pass

            def search(self, **kwargs):
                FakeTavily.queries.append(kwargs["query"])
                return {"results": []}

        with mock.patch.object(agents, "TavilyClient", FakeTavily), \
                mock.patch.dict(os.environ, {"TAVILY_API_KEY": "key"}):
            agents.research_news("contract breach", "model", legal_mode="Non-RERA")
            non_rera_queries = list(FakeTavily.queries)
            FakeTavily.queries.clear()
            agents.research_news("possession delay", "model", legal_mode="RERA")
            rera_queries = list(FakeTavily.queries)
        self.assertTrue(any("consumer commission order" in query for query in non_rera_queries))
        self.assertTrue(any("RERA tribunal order" in query for query in rera_queries))


class ModeSidebarTests(unittest.TestCase):
    def test_sidebar_defaults_to_non_rera_and_can_switch(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), \
                mock.patch.object(qdrant_store, "client", side_effect=AssertionError("Qdrant must not connect at startup")):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
            at.run()
            self.assertEqual(len(at.exception), 0)
            mode_select = next(s for s in at.selectbox if s.label == "Legal mode")
            self.assertEqual(mode_select.value, "Non-RERA")
            labels = [field.label for field in at.text_input]
            self.assertIn("Matter type and forum", labels)
            self.assertNotIn("Project and MahaRERA number", labels)
            mode_select.select("RERA").run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(next(s for s in at.selectbox if s.label == "Legal mode").value, "RERA")
        labels = [field.label for field in at.text_input]
        self.assertIn("Project and MahaRERA number", labels)
        self.assertNotIn("Matter type and forum", labels)


if __name__ == "__main__":
    unittest.main()
