#!/usr/bin/env python3
"""Unit tests for the Context AI add-on. No network, no real keys: urlopen is mocked."""

import http.server
import io
import json
import os
import threading
import unittest
import urllib.error
from unittest import mock

import main as plugin

FAKE_KEY = "sk-test-not-a-real-key"

REQUEST = {
    "action": "explain",
    "word": "bank",
    "lines": ["", "We walked down.", "He sat by the bank.", "The river was calm.", ""],
    "studyLang": "en",
    "nativeLang": "bn",
    "prompt": "Explain 'bank'.\n\n1.\n2. We walked down.\n3. He sat by the bank.\n4. The river was calm.\n5.",
}


def fake_response(payload):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    response = mock.MagicMock()
    response.read.return_value = body
    response.__enter__ = mock.Mock(return_value=response)
    response.__exit__ = mock.Mock(return_value=False)
    return response


def request_with(api):
    request = dict(REQUEST)
    if api is not None:
        request["api"] = api
    return request


class ProviderTest(unittest.TestCase):
    def explain_with(self, api, payload):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            plugin.urllib.request, "urlopen", return_value=fake_response(payload)
        ) as urlopen:
            text = plugin.explain(request_with(api))
        sent = urlopen.call_args[0][0]
        return text, sent, urlopen.call_args[1]["timeout"]

    def test_openai_compatible(self):
        api = {
            "id": "x",
            "name": "Mine",
            "type": "openai",
            "apiKey": FAKE_KEY,
            "baseUrl": "https://example.test/v1/",
            "model": "some-model",
        }
        payload = {"choices": [{"message": {"content": "  A river bank. "}}]}
        text, sent, timeout = self.explain_with(api, payload)
        self.assertEqual(text, "A river bank.")
        self.assertEqual(sent.full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(sent.get_header("Authorization"), "Bearer " + FAKE_KEY)
        body = json.loads(sent.data)
        self.assertEqual(body["model"], "some-model")
        self.assertEqual(body["messages"][0]["content"], REQUEST["prompt"])
        self.assertEqual(timeout, plugin.TIMEOUT_SECONDS)

    def test_openai_defaults_and_no_key_for_local(self):
        api = {"type": "openai", "apiKey": "", "baseUrl": "http://localhost:11434/v1", "model": ""}
        payload = {"choices": [{"message": {"content": [{"type": "text", "text": "Local answer."}]}}]}
        text, sent, _ = self.explain_with(api, payload)
        self.assertEqual(text, "Local answer.")
        self.assertIsNone(sent.get_header("Authorization"))
        self.assertEqual(json.loads(sent.data)["model"], "gpt-4o-mini")

    def test_gemini(self):
        api = {"type": "gemini", "apiKey": FAKE_KEY, "baseUrl": "", "model": ""}
        payload = {"candidates": [{"content": {"parts": [{"text": "River "}, {"text": "edge."}]}}]}
        text, sent, _ = self.explain_with(api, payload)
        self.assertEqual(text, "River edge.")
        self.assertEqual(
            sent.full_url,
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-2.5-flash:generateContent",
        )
        self.assertEqual(sent.get_header("X-goog-api-key"), FAKE_KEY)
        body = json.loads(sent.data)
        self.assertEqual(body["contents"][0]["parts"][0]["text"], REQUEST["prompt"])

    def test_anthropic(self):
        api = {"type": "anthropic", "apiKey": FAKE_KEY, "baseUrl": "", "model": "claude-x"}
        payload = {"content": [{"type": "text", "text": "River edge."}]}
        text, sent, _ = self.explain_with(api, payload)
        self.assertEqual(text, "River edge.")
        self.assertEqual(sent.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(sent.get_header("X-api-key"), FAKE_KEY)
        self.assertEqual(sent.get_header("Anthropic-version"), "2023-06-01")
        body = json.loads(sent.data)
        self.assertEqual(body["model"], "claude-x")
        self.assertEqual(body["max_tokens"], 1024)
        self.assertEqual(body["messages"][0]["content"], REQUEST["prompt"])

    def test_empty_reply_is_plain_error(self):
        api = {"type": "openai", "apiKey": FAKE_KEY, "baseUrl": "", "model": ""}
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            plugin.urllib.request, "urlopen", return_value=fake_response({"choices": []})
        ):
            with self.assertRaises(plugin.ExplainError) as caught:
                plugin.explain(request_with(api))
        self.assertIn("returned nothing", str(caught.exception))

    def test_http_error_never_leaks_key_or_provider_text(self):
        api = {"type": "openai", "apiKey": FAKE_KEY, "baseUrl": "", "model": ""}
        error = urllib.error.HTTPError(
            "https://api.openai.com/v1/chat/completions",
            401,
            "bad key " + FAKE_KEY,
            {},
            io.BytesIO(b'{"error": {"message": "key ' + FAKE_KEY.encode() + b'"}}'),
        )
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            plugin.urllib.request, "urlopen", side_effect=error
        ):
            with self.assertRaises(plugin.ExplainError) as caught:
                plugin.explain(request_with(api))
        self.assertNotIn(FAKE_KEY, str(caught.exception))
        self.assertIn("did not accept the API key", str(caught.exception))

    def test_network_down_is_plain_error(self):
        api = {"type": "gemini", "apiKey": FAKE_KEY, "model": ""}
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            plugin.urllib.request, "urlopen", side_effect=urllib.error.URLError("down")
        ):
            with self.assertRaises(plugin.ExplainError) as caught:
                plugin.explain(request_with(api))
        self.assertIn("Check your internet", str(caught.exception))


class LocalHttpServerTest(unittest.TestCase):
    """One real HTTP round trip to a throwaway local server (no outside network)."""

    def test_openai_over_real_http(self):
        seen = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                seen["path"] = self.path
                seen["authorization"] = self.headers.get("Authorization")
                seen["body"] = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                payload = json.dumps(
                    {"choices": [{"message": {"content": "River edge."}}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            api = {
                "type": "openai",
                "apiKey": FAKE_KEY,
                "baseUrl": "http://127.0.0.1:%d/v1" % server.server_address[1],
                "model": "local-model",
            }
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(plugin.explain(request_with(api)), "River edge.")
        finally:
            server.shutdown()
            thread.join(timeout=5)
        self.assertEqual(seen["path"], "/v1/chat/completions")
        self.assertEqual(seen["authorization"], "Bearer " + FAKE_KEY)
        self.assertEqual(seen["body"]["model"], "local-model")


class ResolveApiTest(unittest.TestCase):
    def test_no_api_no_env_asks_user_to_choose(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(plugin.ExplainError) as caught:
                plugin.explain(request_with(None))
        self.assertIn("Choose an AI service", str(caught.exception))

    def test_missing_key_points_to_addon_settings(self):
        api = {"name": "My Gemini", "type": "gemini", "apiKey": "", "model": ""}
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(plugin.ExplainError) as caught:
                plugin.explain(request_with(api))
        self.assertIn("Settings → Add-ons → Context AI", str(caught.exception))

    def test_deepl_cannot_explain(self):
        api = {"name": "DeepL", "type": "deepl", "apiKey": FAKE_KEY, "model": ""}
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(plugin.ExplainError) as caught:
                plugin.explain(request_with(api))
        self.assertIn("DeepL translates", str(caught.exception))

    def test_env_key_fills_empty_api_key(self):
        api = {"type": "anthropic", "apiKey": "", "model": ""}
        payload = {"content": [{"type": "text", "text": "From env."}]}
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": FAKE_KEY}, clear=True), mock.patch.object(
            plugin.urllib.request, "urlopen", return_value=fake_response(payload)
        ) as urlopen:
            self.assertEqual(plugin.explain(request_with(api)), "From env.")
        self.assertEqual(urlopen.call_args[0][0].get_header("X-api-key"), FAKE_KEY)

    def test_env_only_infers_type_from_key(self):
        payload = {"candidates": [{"content": {"parts": [{"text": "Gemini env."}]}}]}
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY}, clear=True), mock.patch.object(
            plugin.urllib.request, "urlopen", return_value=fake_response(payload)
        ) as urlopen:
            self.assertEqual(plugin.explain(request_with(None)), "Gemini env.")
        self.assertIn("generativelanguage.googleapis.com", urlopen.call_args[0][0].full_url)

    def test_request_key_wins_over_env(self):
        api = {"type": "openai", "apiKey": FAKE_KEY, "baseUrl": "", "model": ""}
        payload = {"choices": [{"message": {"content": "ok"}}]}
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "env-key"}, clear=True), mock.patch.object(
            plugin.urllib.request, "urlopen", return_value=fake_response(payload)
        ) as urlopen:
            plugin.explain(request_with(api))
        self.assertEqual(
            urlopen.call_args[0][0].get_header("Authorization"), "Bearer " + FAKE_KEY
        )


class SettingsTest(unittest.TestCase):
    def test_settings_drive_provider_key_model_and_prompt(self):
        request = request_with(None)
        del request["prompt"]
        request["settings"] = {
            "provider": "anthropic",
            "apiKey": FAKE_KEY,
            "model": "claude-x",
            "baseUrl": "",
            "prompt": "Explain {word} in {line3}",
        }
        payload = {"content": [{"type": "text", "text": "From settings."}]}
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            plugin.urllib.request, "urlopen", return_value=fake_response(payload)
        ) as urlopen:
            self.assertEqual(plugin.explain(request), "From settings.")
        sent = urlopen.call_args[0][0]
        self.assertEqual(sent.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(sent.get_header("X-api-key"), FAKE_KEY)
        body = json.loads(sent.data.decode("utf-8"))
        self.assertEqual(body["model"], "claude-x")
        self.assertEqual(body["messages"][0]["content"], "Explain bank in He sat by the bank.")

    def test_manifest_declares_settings_schema(self):
        import pathlib

        manifest = json.loads(pathlib.Path("plugin.json").read_text())
        fields = {f["key"]: f for f in manifest["settings"]}
        self.assertEqual(set(fields), {"provider", "apiKey", "model", "baseUrl", "prompt"})
        self.assertEqual(fields["apiKey"]["type"], "password")
        self.assertEqual(fields["provider"]["type"], "choice")
        self.assertIn("{cues}", fields["prompt"]["default"])


class PromptTest(unittest.TestCase):
    def test_prompt_built_from_word_and_lines(self):
        request = request_with(None)
        del request["prompt"]
        prompt = plugin.build_prompt(request)
        self.assertIn("explain what 'bank' means in line 3", prompt)
        self.assertIn("3. He sat by the bank.", prompt)
        self.assertIn("Answer in the language with code 'bn'", prompt)

    def test_unfilled_template_is_filled(self):
        request = request_with(None)
        request["prompt"] = "Explain {word} in {line3}"
        self.assertEqual(
            plugin.build_prompt(request), "Explain bank in He sat by the bank."
        )

    def test_template_without_cues_gets_dialogue_appended(self):
        rendered = plugin.render_prompt("Explain {word}.", "bank", REQUEST["lines"])
        self.assertIn("Surrounding dialogue", rendered)
        self.assertIn("3. He sat by the bank.", rendered)


class MainTest(unittest.TestCase):
    def run_main(self, request):
        stdin = io.StringIO(request if isinstance(request, str) else json.dumps(request))
        stdout = io.StringIO()
        with mock.patch.object(plugin.sys, "stdin", stdin), mock.patch.object(
            plugin.sys, "stdout", stdout
        ):
            plugin.main()
        return json.loads(stdout.getvalue())

    def test_setup_downloads_nothing(self):
        self.assertEqual(self.run_main({"action": "setup"}), {"ok": True})

    def test_explain_reply_shape(self):
        with mock.patch.object(plugin, "explain", return_value="A river bank."):
            reply = self.run_main(request_with({"type": "openai"}))
        self.assertEqual(reply, {"ok": True, "text": "A river bank."})

    def test_failure_reply_shape(self):
        with mock.patch.object(
            plugin, "explain", side_effect=plugin.ExplainError("Plain words.")
        ):
            reply = self.run_main(request_with({"type": "openai"}))
        self.assertEqual(
            reply, {"ok": False, "error": "Plain words.", "message": "Plain words."}
        )

    def test_bad_json_and_unknown_action(self):
        for request in ("not json", {"action": "dance"}):
            reply = self.run_main(request)
            self.assertFalse(reply["ok"])
            self.assertEqual(reply["error"], reply["message"])


if __name__ == "__main__":
    unittest.main()
