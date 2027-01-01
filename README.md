# Context AI — LangPlayer add-on

Explain a clicked word in its subtitle context in
[LangPlayer](https://github.com/profile-palash/langplayer-desktop): what
the word means in that line, given the lines around it, including idioms
and phrases. The explanation is made by an outside AI API you choose —
OpenAI-compatible (OpenAI itself, or another endpoint with the same shape,
including a local one), Gemini, or Anthropic — so a provider change is
fixed by updating this add-on alone, without waiting for a LangPlayer
update.

Install it in LangPlayer under **Settings → Add-ons**. Its own settings
appear under its Add-ons row (and under **Settings → Word help**): AI
service, API key, model, service address and prompt are declared by this
add-on, shown and stored by LangPlayer on your computer, and passed only
to this add-on. Removing or switching it off in Add-ons stops word explanations
from being asked online. Offline dictionary packs keep working either way.

**Privacy, in plain words:** this is an *online* add-on. When you click a
word, the word and the nearby subtitle lines are sent over HTTPS to the AI
service you chose — that is how the explanation is made. Nothing else is
sent: not your library, saved words, or account data. Your API key is sent
only to that AI service, in the request header; this add-on never logs it,
stores it, or puts it in a reply. If you do not want words and lines sent
online, do not install this add-on; use offline dictionary packs instead.
The AI service's own terms and prices apply to the requests it receives.

## How LangPlayer talks to it

One JSON request on stdin, one JSON reply on stdout, then the add-on exits —
nothing stays running and no memory is used while you watch.

```json
{"action": "setup"}
{"action": "explain", "word": "bank",
 "lines": ["", "We walked down.", "He sat by the bank.", "The river was calm.", ""],
 "studyLang": "en", "nativeLang": "bn",
 "settings": {"provider": "openai", "apiKey": "...", "model": "",
              "baseUrl": "", "prompt": "Explain '{word}'... {cues}"}}
```

`lines` is the five subtitle lines around the word; line 3 contains it.
`settings` holds this add-on's own settings (`provider` is `openai`,
`gemini` or `anthropic`; empty `model`/`baseUrl` use this add-on's
defaults, so an add-on update can change them without a LangPlayer
release). `{word}`, `{cues}` and `{line1}`–`{line5}` placeholders in the
prompt setting are filled in by the add-on. An older LangPlayer's
`api`/`prompt` request fields are still accepted.

Reply: `{"ok": true, "text": "..."}`. On failure (no API chosen, no key,
no internet, the service over its limit, …) it replies
`{"ok": false, "error": "<plain-language text>", "message": "<same text>"}`
and LangPlayer shows that plain text. A provider's own error text is never
passed through, so nothing it echoes reaches the screen.

Setup downloads nothing: `{"action": "setup"}` simply replies
`{"ok": true}`.

### Running it by hand (environment variables)

When the request settings have no key, the add-on
falls back to environment variables. LangPlayer strips key-like variables
from the environment it hands plugins, so in the app the key always comes
in the request; these are for trying the add-on from a terminal:

| Variable | Meaning |
| --- | --- |
| `CONTEXT_AI_TYPE` | `openai`, `gemini` or `anthropic` (else guessed from which key below is set) |
| `CONTEXT_AI_API_KEY` | API key for whichever type is used |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) / `ANTHROPIC_API_KEY` | Provider key |
| `CONTEXT_AI_MODEL` | Model name (else the provider default) |
| `CONTEXT_AI_BASE_URL` | OpenAI-compatible base URL (else `https://api.openai.com/v1`) |

An OpenAI-compatible endpoint may have no key at all (a local one, for
example); Gemini and Anthropic always need a key.

## Development

```sh
python3 -m unittest test_plugin -v   # mocked providers, no network, no real keys
echo '{"action":"explain","word":"bank","lines":["","","He sat by the bank.","",""],"prompt":"Explain bank in line 3."}' | OPENAI_API_KEY=... python3 main.py
python3 make_release.py              # release zip + latest.json
```

## Licence

MIT — see `LICENSE`. The AI APIs are third-party services; their terms
apply to the requests this add-on makes.

## Add-on contract

`plugin.json` declares this add-on's category, capabilities,
languages/hosts, sign-in needs, setup and settings schema version 2
for LangPlayer's pluggable add-on core. The older fields stay, so
LangPlayer 0.1.16 keeps working with it.
