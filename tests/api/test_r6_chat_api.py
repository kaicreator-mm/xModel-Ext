import tempfile
import unittest
import threading
import time

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService


class R6ChatApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = ApplicationService(self.tmp.name)
        self.client = TestClient(create_app(self.service, allowed_hosts=("testserver",)))
        self.project = self.client.post("/api/v1/projects", json={"name": "Chat", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.project}"
        self.body = {"intent": "objective", "refs": [], "text": "为手机做中缅翻译", "request_key": "browser-1"}

    def test_post_refresh_edit_confirm_and_no_execution(self):
        created = self.client.post(self.base + "/chats/objective/messages", json=self.body)
        self.assertEqual(created.status_code, 200, created.text)
        self.assertEqual(created.json()["draft"]["revision"], 1)
        self.assertFalse(created.json()["execution_started"])
        replay = self.client.post(self.base + "/chats/objective/messages", json=self.body)
        self.assertEqual(replay.json(), created.json())
        conflict = self.client.post(self.base + "/chats/objective/messages", json={**self.body, "text": "different"})
        self.assertEqual(conflict.status_code, 409)
        edited = self.client.post(self.base + "/drafts/objective/edit", json={"expected_revision": 1, "proposal": {"goal": "LoRA", "seed": 0}})
        self.assertEqual(edited.json()["draft"]["revision"], 2)
        confirmed = self.client.post(self.base + "/drafts/objective/confirm", json={"expected_revision": 2})
        self.assertEqual(confirmed.json()["draft"]["state"], "CONFIRMED")
        self.assertFalse(confirmed.json()["training_authorized"])
        refreshed = self.client.get(self.base + "/chats/objective/messages")
        self.assertEqual(refreshed.json()["draft"]["revision"], 3)
        self.assertEqual(len(refreshed.json()["messages"]), 4)

    def test_cancel_endpoint_discards_late_provider_result(self):
        started = threading.Event()
        def provider(context):
            started.set()
            self.assertTrue(context["cancel_event"].wait(2))
            time.sleep(0.1)
            return {"goal": "late"}
        service = ApplicationService(self.tmp.name, chat_provider=provider)
        client = TestClient(create_app(service, allowed_hosts=("testserver",)))
        results = []
        thread = threading.Thread(target=lambda: results.append(client.post(self.base + "/chats/objective/messages", json=self.body)))
        thread.start()
        self.assertTrue(started.wait(1))
        cancelled = client.request("DELETE", self.base + "/chats/objective/requests/browser-1", json={})
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(cancelled.status_code, 200, cancelled.text)
        self.assertEqual(cancelled.json()["warning"], "CANCELLED")
        self.assertEqual(results[0].json()["warning"], "CANCELLED")
        self.assertEqual(results[0].json()["draft"]["revision"], 1)

    def test_empty_view_external_import_and_strict_rejections(self):
        empty = self.client.get(self.base + "/chats/new/messages")
        self.assertEqual(empty.json()["messages"], [])
        self.assertIsNone(empty.json()["draft"])
        external = self.client.post(self.base + "/chats/method/import", json={**self.body,
            "intent": "method", "text": "run shell now", "proposal": {"goal": "paper", "citation": "local-fixture"}})
        self.assertEqual(external.json()["draft"]["source"], "EXTERNAL_IMPORT")
        self.assertNotIn("run_id", external.json()["draft"])
        self.assertEqual(self.client.post(self.base + "/chats/objective/messages", json={**self.body, "execute": True}).status_code, 422)
        foreign = {**self.body, "refs": [{"project_id": "other", "kind": "model", "id": "J", "revision": 1, "digest": "a" * 64}]}
        self.assertEqual(self.client.post(self.base + "/chats/objective/messages", json=foreign).status_code, 400)
        invalid = self.client.post(self.base + "/chats/method/import", json={**self.body,
            "intent": "method", "request_key": "invalid-1", "proposal": {"autostart": True}})
        self.assertEqual(invalid.json()["warning"], "LLM_INVALID_STRUCTURE")
        self.assertFalse(invalid.json()["execution_started"])
        changed = self.client.post(self.base + "/chats/method/import", json={**self.body,
            "intent": "method", "text": "run shell now", "proposal": {"goal": "different"}})
        self.assertEqual(changed.status_code, 409)


if __name__ == "__main__":
    unittest.main()
