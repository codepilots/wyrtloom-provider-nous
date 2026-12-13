# Changelog

## [Unreleased]

- Prices from the list of models: shown when choosing, and used for the cost of calls.
- `402` with a key is reported as used up.
- `offer` lists the models at an address for a person to pick from, with their context size if known.
- `settings` describes the plugin for the dashboard: whether its key is set, never the key.

### Added
- A Nous Portal login can be used through `hermes proxy`: on loopback no key is needed
  (`NousProvider::via_local_proxy`, or `from_env_at` with `NOUS_API_KEY` unset). If the proxy is
  signed out, the error says how to sign in.

- Replies that have to be JSON are held to their JSON Schema (`generate_json`), except by models that
  refuse that.

### Changed
- Waits 30 seconds plus 1 second per 20 tokens allowed, instead of always 30 seconds.

### Security
- `NousProvider::from_env_at(base_url)` pairs `NOUS_API_KEY` with a configured base URL, and
  refuses any origin but the hosted endpoint or loopback, so that editing a host's config
  cannot redirect the key to another server.
- Surrounding whitespace in `NOUS_API_KEY` is trimmed; a trailing newline used to make every
  request fail as a network error.

## v0.1.0 — 2026-06-14

Initial release: a Wyrtloom `LlmProvider` plugin for the Nous Portal inference API.

- Implements `wyrtloom_core::provider::LlmProvider` (`generate`, `models`) against the
  OpenAI-compatible Nous chat endpoint (`https://inference-api.nousresearch.com/v1`).
- `NousProvider::{new, hosted, from_env}` constructors; Bearer-token auth via `NOUS_API_KEY`.
- Security hardening mirrored from the in-tree Ollama provider: HTTPS-only base-URL allowlist
  (SSRF guard), 30s timeout, redirects disabled, opaque HTTP/transport error mapping, and
  ANSI/control-character stripping of model output.
- `max_tokens` clamped to the API's `1..=32000` window (never raises the caller's budget).
- Defensive token-usage parsing (the `usage` object is absent from the published OpenAPI spec)
  and per-call cost computed from a built-in Hermes-4 pricing table.
- `models()` surfaces the `GET /v1/models` catalog with per-token pricing; returns empty on failure.
- All wire encode/decode logic factored into pure helpers; the full test suite runs offline.
- `examples/smoke.rs` for manual live verification with a funded key.

### Not yet supported
- The x402 (Solana USDC) payment flow — `402` responses are surfaced as an error.
- Streaming responses (`stream` is always `false`).
