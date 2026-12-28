#!/usr/bin/env python3
"""Context AI add-on for LangPlayer (plugin type "context").

LangPlayer sends one JSON request on stdin and reads one JSON reply on
stdout, then this program exits -- nothing stays running and no memory is
used while you watch:

    {"action": "setup"}
    {"action": "explain", "word": "bank",
     "lines": ["", "", "He sat by the bank.", "", ""],
     "studyLang": "en", "nativeLang": "bn",
     "prompt": "<the prompt LangPlayer already filled in>",
     "api": {"id": "...", "name": "My API", "type": "openai",
             "apiKey": "...", "baseUrl": "https://api.openai.com/v1",
             "model": "gpt-4o-mini"}}

Reply: {"ok": true, "text": "..."} or, on failure,
{"ok": false, "error": "<plain-language text>", "message": "<same text>"}.
The "message" copy is what LangPlayer's plugin runner shows the user.

The word and the nearby subtitle lines are sent over HTTPS to the outside
AI API the user chose in LangPlayer (OpenAI-compatible, Gemini or
Anthropic) -- that is how the explanation is made. The API key arrives in
the request's "api" object (the entry LangPlayer keeps under
Settings -> AI APIs, with the model chosen for Context AI already applied);
when it is absent or has no key, environment variables are used instead
(see README), which is handy when running this add-on by hand. The key is
only ever put in the request header to that API: it is never logged,
stored, or included in a reply.

Provider code lives here, not in LangPlayer, so a provider change is fixed
by updating this add-on alone.
"""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

# LangPlayer gives a context add-on 60 seconds; stay well inside it.
TIMEOUT_SECONDS = 45
USER_AGENT = "LangPlayer Context AI add-on (https://github.com/profile-palash/langplayer-plugin-context)"

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-3-5-haiku-latest",
}
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"

# Environment fallbacks, used only when the request carries no usable
# "api" entry/key. LangPlayer strips key-like variables from the
# environment it hands plugins, so in the app the key comes in the
# request; these are for running/testing the add-on by hand.
ENV_KEYS = {
    "openai": ("CONTEXT_AI_API_KEY", "OPENAI_API_KEY"),
    "gemini": ("CONTEXT_AI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "anthropic": ("CONTEXT_AI_API_KEY", "ANTHROPIC_API_KEY"),
}

# LangPlayer's own default prompt (src/contextprompt.h), used only when
# the request has no prompt of its own.
DEFAULT_PROMPT_TEMPLATE = (
    "In 2 short sentences, explain what '{word}' means in line 3 given the "
    "surrounding dialogue. If used as an idiom or phrase, give its "
    "definition too.\n\n{cues}"
)


class ExplainError(Exception):
    """A failure whose text is plain language and safe to show the user."""


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def render_prompt(template, word, lines):
    """Fill {word}, {cues} and {line1}..{line5} like LangPlayer does.

    Line 3 is the subtitle that contains the word; missing lines stay
    blank so the clicked cue keeps its place.
    """
    lines = [_text(line) if isinstance(line, str) else "" for line in (lines or [])]
    lines = (lines + [""] * 5)[:5]
    cues = "\n".join("%d. %s" % (i + 1, lines[i]) for i in range(5))
    out = template or DEFAULT_PROMPT_TEMPLATE
    has_cues = any(
        marker in out
        for marker in ("{cues}", "{line1}", "{line2}", "{line3}", "{line4}", "{line5}")
    )
    out = out.replace("{word}", word).replace("{cues}", cues)
    for i in range(5):
        out = out.replace("{line%d}" % (i + 1), lines[i])
    if not has_cues:
        # A template without the dialogue would leave the model guessing.
        out += (
            "\n\nSurrounding dialogue (line 3 is the subtitle that "
            "contains the word):\n" + cues
        )
    return out


def build_prompt(request):
    word = _text(request.get("word"))
    lines = request.get("lines") if isinstance(request.get("lines"), list) else []
    prompt = request.get("prompt") if isinstance(request.get("prompt"), str) else ""
    if prompt.strip():
        # LangPlayer sends the prompt already filled in; only fill it
        # here if placeholders were left for the add-on.
        if any(marker in prompt for marker in ("{word}", "{cues}", "{line")):
            return render_prompt(prompt, word, lines)
        return prompt.strip()
    if not word:
        raise ExplainError("There is no word to explain.")
    rendered = render_prompt("", word, lines)
    native = _text(request.get("nativeLang"))
    study = _text(request.get("studyLang"))
    if native and native.lower() != study.lower():
        rendered += "\n\nAnswer in the language with code '%s'." % native
    return rendered


def resolve_api(request):
    """The AI API to ask: the request's "api" entry, else the environment.

    Returns a dict with type/name/apiKey/baseUrl/model. The entry shape is
    LangPlayer's Settings -> AI APIs entry ({id, name, type, apiKey,
    baseUrl, model}); a few obvious aliases are accepted too.
    """
    api = request.get("api") if isinstance(request.get("api"), dict) else {}
    api_type = _text(api.get("type") or api.get("provider")).lower()
    key = _text(api.get("apiKey") or api.get("api_key") or api.get("key"))
    base_url = _text(api.get("baseUrl") or api.get("base_url") or api.get("url"))
    model = _text(api.get("model"))
    name = _text(api.get("name"))

    if not api_type:
        api_type = _text(os.environ.get("CONTEXT_AI_TYPE")).lower()
    if not api_type:
        # No type named anywhere: go by whichever provider key is set.
        for candidate, env_names in ENV_KEYS.items():
            if any(os.environ.get(env_name) for env_name in env_names[1:]):
                api_type = candidate
                break
    if not api_type:
        raise ExplainError("Choose an AI API under Settings → Context AI.")
    if api_type == "deepl":
        raise ExplainError(
            "DeepL translates text and cannot explain a word in context. "
            "Choose another AI API under Settings → Context AI."
        )
    if api_type not in DEFAULT_MODELS:
        raise ExplainError(
            "That AI API type cannot explain a word in context. "
            "Choose another AI API under Settings → Context AI."
        )

    if not key:
        for env_name in ENV_KEYS[api_type]:
            key = _text(os.environ.get(env_name))
            if key:
                break
    if not model:
        model = _text(os.environ.get("CONTEXT_AI_MODEL")) or DEFAULT_MODELS[api_type]
    if not base_url:
        base_url = _text(os.environ.get("CONTEXT_AI_BASE_URL"))
    if api_type == "openai" and not base_url:
        base_url = DEFAULT_OPENAI_BASE_URL
    # An OpenAI-compatible endpoint may be a local one with no key;
    # Gemini and Anthropic always need one (same rule as LangPlayer).
    if not key and api_type != "openai":
        raise ExplainError(
            "Add an API key for %s under Settings → AI APIs." % (name or api_type)
        )
    return {
        "type": api_type,
        "name": name,
        "apiKey": key,
        "baseUrl": base_url.rstrip("/"),
        "model": model,
    }


def post_json(url, body, headers):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=dict({"Content-Type": "application/json", "User-Agent": USER_AGENT}, **headers),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            raw = response.read(4 * 1024 * 1024)
    except urllib.error.HTTPError as exc:
        # Plain words only: the provider's own error text is not passed
        # through, so nothing it echoes (a key, jargon) reaches the user.
        if exc.code in (401, 403):
            raise ExplainError(
                "The AI API did not accept the API key. "
                "Check it under Settings → AI APIs."
            )
        if exc.code == 429:
            raise ExplainError(
                "The AI API is over its limit right now. Wait a bit and try again."
            )
        raise ExplainError(
            "The AI API could not explain that right now (error %d). "
            "Try again in a moment." % exc.code
        )
    except Exception:
        raise ExplainError(
            "Could not reach the AI API. Check your internet and try again."
        )
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        raise ExplainError("The AI API sent back something unreadable. Try again.")


def explain_openai(api, prompt):
    headers = {}
    if api["apiKey"]:
        headers["Authorization"] = "Bearer " + api["apiKey"]
    data = post_json(
        api["baseUrl"] + "/chat/completions",
        {
            "model": api["model"],
            "messages": [{"role": "user", "content": prompt}],
        },
        headers,
    )
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = ""
    if isinstance(content, list):
        # Some OpenAI-compatible endpoints answer with content parts.
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return content.strip() if isinstance(content, str) else ""


def explain_gemini(api, prompt):
    model = api["model"]
    if model.startswith("models/"):
        model = model[len("models/"):]
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + urllib.parse.quote(model, safe="-._~")
        + ":generateContent"
    )
    data = post_json(
        url,
        {"contents": [{"parts": [{"text": prompt}]}]},
        {"x-goog-api-key": api["apiKey"]},
    )
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        return ""
    return "".join(
        part.get("text", "") for part in parts if isinstance(part, dict)
    ).strip()


def explain_anthropic(api, prompt):
    data = post_json(
        "https://api.anthropic.com/v1/messages",
        {
            "model": api["model"],
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
        },
        {"x-api-key": api["apiKey"], "anthropic-version": "2023-06-01"},
    )
    content = data.get("content") if isinstance(data, dict) else None
    if not isinstance(content, list):
        return ""
    return "".join(
        part.get("text", "") for part in content if isinstance(part, dict)
    ).strip()


PROVIDERS = {
    "openai": explain_openai,
    "gemini": explain_gemini,
    "anthropic": explain_anthropic,
}


def explain(request):
    api = resolve_api(request)
    prompt = build_prompt(request)
    text = PROVIDERS[api["type"]](api, prompt)
    if not text:
        raise ExplainError("The model returned nothing. Try again.")
    return text


def _reply(payload):
    print(json.dumps(payload, ensure_ascii=False))


def _fail(message):
    # "error" is the contract field; "message" is the same plain text for
    # LangPlayer's plugin runner, which shows that field to the user.
    _reply({"ok": False, "error": message, "message": message})


def main():
    try:
        request = json.load(sys.stdin)
    except Exception:
        _fail("The Context AI add-on could not read that request.")
        return
    if not isinstance(request, dict):
        _fail("The Context AI add-on could not read that request.")
        return
    action = request.get("action")
    if action == "setup":
        # Nothing to download or prepare: the AI API is asked per word.
        _reply({"ok": True})
        return
    if action != "explain":
        _fail("The Context AI add-on could not explain that.")
        return
    try:
        text = explain(request)
    except ExplainError as exc:
        _fail(str(exc))
        return
    except Exception:
        # Plain words only; no provider or key details in the reply.
        _fail("The Context AI add-on could not explain that right now. Try again.")
        return
    _reply({"ok": True, "text": text})


if __name__ == "__main__":
    main()
