//! Wyrtloom `LlmProvider` plugin for the **Nous Portal** hosted inference API
//! (Nous Research — Hermes-4 models), an OpenAI-compatible chat endpoint at
//! `https://inference-api.nousresearch.com/v1`.
//!
//! This crate lives outside the Wyrtloom monorepo and depends only on the locked
//! `wyrtloom-core` trait surface — a demonstration of the out-of-tree plugin model.
//!
//! Security posture mirrors the in-tree `plugin-provider-ollama` reference:
//!   * HTTPS-only base URL allowlist (SSRF guard) — cf. Ollama finding 006
//!   * bounded request timeout, redirects disabled — finding 006
//!   * transport/HTTP errors mapped to opaque [`ProviderError`] categories — finding 021
//!   * model output stripped of ANSI/control sequences before return — finding 007
//!
//! All wire encoding/decoding lives in pure, side-effect-free helpers so the test
//! suite exercises the full contract with zero network access.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use wyrtloom_core::provider::{
    ContentBlock, GenerationRequest, GenerationResponse, LlmProvider, MessageRole, ModelDescriptor,
    Price, ProviderError, Usage,
};
use wyrtloom_core::settings::{Field, Settings};
use wyrtloom_core::types::{ModelId, Money};

/// Default Nous Portal inference base URL (note: the *inference* host, not the portal).
pub const NOUS_BASE_URL: &str = "https://inference-api.nousresearch.com/v1";

/// Environment variable read by [`NousProvider::from_env`].
pub const API_KEY_ENV: &str = "NOUS_API_KEY";

/// What a page can show about this plugin. The model is in `[provider]`.
pub fn settings() -> Settings {
    Settings {
        title: "Nous",
        about: "Nous Research. Cards, and files on them, are sent there.",
        fields: vec![Field::secret("api_key", "Key", "Set NOUS_API_KEY where Wyrtloom is started. Not needed with a local hermes proxy.", API_KEY_ENV)],
    }
}

/// Nous API hard limit on `max_tokens` (OpenAPI: 1–32000).
const MAX_TOKENS_CEILING: u32 = 32_000;

/// Maximum response body we will buffer before deserializing (8 MiB). A
/// well-behaved chat/models response is a few KiB; this cap bounds memory use so a
/// compromised or buggy provider cannot exhaust memory with an unbounded body
/// (memory-DoS guard).
const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// Longer replies get no more time than this many tokens do.
const MAX_WAIT_TOKENS: u32 = 16 * 1024;

/// What is reported when the local proxy has no usable portal sign-in.
const PROXY_SIGNED_OUT: &str = "the local proxy is not signed in to the Nous Portal; \
    run `hermes auth add nous --type oauth`";

/// How long to wait for a reply of at most `tokens`: 30 seconds, and then a pace of 20
/// tokens a second. The reply arrives all at once, so a long one needs more time.
fn patience(tokens: u32) -> Duration {
    Duration::from_secs(30 + u64::from(tokens.min(MAX_WAIT_TOKENS) / 20))
}

/// A Wyrtloom LLM provider backed by the Nous Portal inference API.
pub struct NousProvider {
    base_url: String,
    /// `None` for a local proxy that adds the credential itself.
    api_key: Option<String>,
    client: reqwest::blocking::Client,
    /// Models that refused a request for JSON of a given shape.
    unshaped: Mutex<HashSet<ModelId>>,
    /// Prices from the list of models, once it was read.
    prices: Mutex<Option<HashMap<ModelId, Price>>>,
}

impl NousProvider {
    /// Construct a provider for an explicit `api_key` and `base_url`.
    ///
    /// `base_url` must be `https://…` (or `http://localhost`/`http://127.0.0.1` for a
    /// local mock server in tests). The HTTP client is hardened: bounded timeout, no
    /// redirect following.
    pub fn new(api_key: impl Into<String>, base_url: impl Into<String>) -> Result<Self, String> {
        let api_key = api_key.into();
        if api_key.trim().is_empty() {
            return Err("Nous API key must not be empty".to_string());
        }
        Self::build(Some(api_key), base_url.into())
    }

    /// Construct for a proxy on this machine that is signed in to the Nous Portal and
    /// adds the credential itself, such as `hermes proxy start`. Loopback only, and
    /// nothing is sent as a credential.
    pub fn via_local_proxy(base_url: impl Into<String>) -> Result<Self, String> {
        let base_url = base_url.into();
        validate_base_url(&base_url)?;
        if !is_loopback(&base_url) {
            return Err("only a proxy on this machine can be used without an API key".to_string());
        }
        Self::build(None, base_url)
    }

    fn build(api_key: Option<String>, base_url: String) -> Result<Self, String> {
        validate_base_url(&base_url)?;
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(30))
            // LLM APIs never redirect; following one would enable SSRF (cf. finding 006).
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;
        Ok(Self { base_url, api_key, client, unshaped: Mutex::default(), prices: Mutex::default() })
    }

    /// Construct against the hosted Nous Portal endpoint with an explicit key.
    pub fn hosted(api_key: impl Into<String>) -> Result<Self, String> {
        Self::new(api_key, NOUS_BASE_URL)
    }

    /// Construct from the `NOUS_API_KEY` environment variable, targeting the hosted endpoint.
    pub fn from_env() -> Result<Self, String> {
        Self::from_env_at(NOUS_BASE_URL)
    }

    /// Construct from the `NOUS_API_KEY` environment variable and a `base_url`
    /// taken from configuration.
    ///
    /// The key is only ever sent to the hosted Nous endpoint, or to loopback for
    /// a local mock. Otherwise anyone able to edit the configuration, but not to
    /// read the environment, could collect the key by pointing `base_url` at a
    /// server of their own. Use [`new`](Self::new) to pair a key with another host.
    ///
    /// On loopback the key may be missing: see [`via_local_proxy`](Self::via_local_proxy).
    pub fn from_env_at(base_url: &str) -> Result<Self, String> {
        Self::with_env_key(std::env::var(API_KEY_ENV).ok(), base_url)
    }

    fn with_env_key(key: Option<String>, base_url: &str) -> Result<Self, String> {
        validate_base_url(base_url)?;
        if !may_receive_env_key(base_url) {
            return Err(format!(
                "{API_KEY_ENV} is only sent to {NOUS_BASE_URL} or loopback; refusing this base_url"
            ));
        }
        if key.is_none() && is_loopback(base_url) {
            return Self::via_local_proxy(base_url);
        }
        let key = key.ok_or_else(|| format!("environment variable {API_KEY_ENV} is not set"))?;
        // A stray newline would otherwise make every request fail as a "network error".
        Self::new(key.trim(), base_url)
    }

    fn authorized(
        &self,
        req: reqwest::blocking::RequestBuilder,
    ) -> reqwest::blocking::RequestBuilder {
        match &self.api_key {
            Some(key) => req.bearer_auth(key),
            None => req,
        }
    }

    /// Like [`map_status`], but a refusal by a local proxy is about its own sign-in,
    /// not about a key of ours.
    fn failure(&self, status: u16) -> Option<ProviderError> {
        match status {
            401 if self.api_key.is_none() => Some(ProviderError::Provider(PROXY_SIGNED_OUT.into())),
            // It also means that no key was sent, which is not so here.
            402 if self.api_key.is_some() => Some(ProviderError::UsedUp),
            _ => map_status(status),
        }
    }
}

/// How a chat request went.
enum Sent {
    Reply(GenerationResponse),
    /// The API found fault with the request itself.
    Refused(ProviderError),
}

impl NousProvider {
    fn chat(&self, req: &GenerationRequest, schema: Option<&str>) -> Result<Sent, ProviderError> {
        // A zero output budget cannot be honoured (the API floor is 1 token), and
        // silently raising it would violate the contract's "must respect the budget".
        if req.max_output_tokens == 0 {
            return Err(ProviderError::BudgetExceeded);
        }
        let body = with_schema(build_chat_body(req), schema)?;
        let url = format!("{}/chat/completions", self.base_url);

        let wait = patience(req.max_output_tokens);
        let resp = self
            .authorized(self.client.post(&url))
            .timeout(wait)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body)
            .send()
            // Categorise transport failures without leaking host/internal detail (finding 021).
            .map_err(|e| {
                if e.is_timeout() {
                    ProviderError::Transport(format!("no reply within {} seconds", wait.as_secs()))
                } else if e.is_connect() {
                    ProviderError::Transport("connection refused".into())
                } else {
                    ProviderError::Transport("network error".into())
                }
            })?;

        let status = resp.status().as_u16();
        if let Some(err) = self.failure(status) {
            return if matches!(status, 400 | 404 | 422) { Ok(Sent::Refused(err)) } else { Err(err) };
        }

        let bytes = read_bounded_body(resp)?;
        let json: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|_| ProviderError::Transport("response decode failed".into()))?;

        let mut reply = parse_chat_response(&json, &req.model)?;
        if reply.usage.cost.is_none() {
            reply.usage.cost = self.listed_cost(&req.model, &reply.usage);
        }
        Ok(Sent::Reply(reply))
    }

    fn list(&self, wait: Duration) -> Result<Vec<ModelDescriptor>, ProviderError> {
        let url = format!("{}/models", self.base_url);
        let resp = self.authorized(self.client.get(&url)).timeout(wait).send();
        let resp = resp.map_err(|_| ProviderError::Transport("nothing answers there".into()))?;
        if let Some(error) = map_status(resp.status().as_u16()) {
            return Err(error);
        }
        let bytes = read_bounded_body(resp)?;
        let json: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|_| ProviderError::Provider("what answers there has no list of models".into()))?;
        Ok(parse_models(&json))
    }

    /// What a call cost by the list of models, which is read once. `None` if that does not
    /// say, as for long requests that cost more than the listed price.
    fn listed_cost(&self, model: &str, usage: &Usage) -> Option<Money> {
        let mut prices = self.prices.lock().unwrap_or_else(PoisonError::into_inner);
        if prices.is_none() {
            // The reply is already here, so it does not wait long.
            let models = self.list(Duration::from_secs(10)).ok()?;
            *prices = Some(models.into_iter().filter_map(|m| Some((m.id, m.price?))).collect());
        }
        let price = prices.as_ref()?.get(model)?;
        if price.more_above.is_some_and(|most| usage.input_tokens >= most) {
            return None;
        }
        Some(Money::usd((usage.input_tokens as f64 * price.input + usage.output_tokens as f64 * price.output) / 1e6))
    }
}

impl LlmProvider for NousProvider {
    fn generate(&self, req: GenerationRequest) -> Result<GenerationResponse, ProviderError> {
        match self.chat(&req, None)? {
            Sent::Reply(reply) => Ok(reply),
            Sent::Refused(err) => Err(err),
        }
    }

    /// Asks for the shape to be enforced. Not every model behind the API can do that, so
    /// one that refuses is asked again without, and from then on always without.
    fn generate_json(
        &self,
        req: GenerationRequest,
        schema: &str,
    ) -> Result<GenerationResponse, ProviderError> {
        let unshaped = || self.unshaped.lock().unwrap_or_else(PoisonError::into_inner);
        if !unshaped().contains(&req.model) {
            if let Sent::Reply(reply) = self.chat(&req, Some(schema))? {
                return Ok(reply);
            }
            let reply = self.generate(req.clone())?;
            // Only now is it clear that the shape was the trouble.
            unshaped().insert(req.model);
            return Ok(reply);
        }
        self.generate(req)
    }

    fn models(&self) -> Vec<ModelDescriptor> {
        self.offer().unwrap_or_default()
    }

    fn offer(&self) -> Result<Vec<ModelDescriptor>, ProviderError> {
        self.list(Duration::from_secs(30))
    }
}

// ---------------------------------------------------------------------------
// Pure helpers (no I/O) — the entire wire contract, unit-testable offline.
// ---------------------------------------------------------------------------

/// Read a response body into memory, rejecting anything larger than
/// [`MAX_RESPONSE_BYTES`] (memory-DoS guard).
///
/// A declared `Content-Length` over the cap is rejected up front without reading.
/// Crucially, the body is then read through a `Read::take` limited to one byte past
/// the cap, so even a chunked/length-less or Content-Length-spoofing oversize body
/// is never fully buffered: at most `MAX_RESPONSE_BYTES + 1` bytes are ever
/// allocated before we bail. Errors map to an opaque [`ProviderError::Transport`]
/// (finding 021).
fn read_bounded_body(mut resp: reqwest::blocking::Response) -> Result<Vec<u8>, ProviderError> {
    use std::io::Read;

    if let Some(len) = resp.content_length() {
        if len > MAX_RESPONSE_BYTES as u64 {
            return Err(ProviderError::Transport("response too large".into()));
        }
    }

    // Read at most one byte beyond the cap. If we actually receive that many bytes,
    // the body is over the limit and we reject without buffering the rest.
    let mut buf = Vec::new();
    let limit = MAX_RESPONSE_BYTES as u64 + 1;
    resp.by_ref()
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|_| ProviderError::Transport("network error".into()))?;
    if buf.len() as u64 > MAX_RESPONSE_BYTES as u64 {
        return Err(ProviderError::Transport("response too large".into()));
    }
    Ok(buf)
}

/// Validate the base URL: HTTPS only, with `http://localhost` / `http://127.0.0.1`
/// permitted for test mock servers.
///
/// Uses real URL parsing (not string prefix matching) to defeat SSRF bypasses such
/// as `http://localhost@evil.com` (userinfo), `http://localhost.evil.com` and
/// `http://127.0.0.1.evil/` (subdomain/suffix tricks). Any URL carrying userinfo is
/// rejected outright, and the http allowlist requires an *exact* host match.
/// Build a redacted, log-safe description of a parsed URL: scheme + host only,
/// never the path, query, or userinfo. A `base_url` may carry `user:password@`,
/// so the raw string must NEVER be interpolated into an error/log message —
/// doing so would leak the password (finding: SSRF rejection echoes password).
fn redact_url(parsed: &url::Url) -> String {
    match parsed.host_str() {
        Some(host) => format!("{}://{host}", parsed.scheme()),
        None => format!("{}://<no-host>", parsed.scheme()),
    }
}

fn validate_base_url(raw: &str) -> Result<(), String> {
    // Do not echo `raw`: an unparseable string may still contain `user:password@`.
    let parsed = url::Url::parse(raw)
        .map_err(|_| "base_url is not a valid URL".to_string())?;

    // Reject any embedded credentials (e.g. http://localhost@evil.com): a non-empty
    // username or password means the *authority* host is not what a prefix check sees.
    if !parsed.username().is_empty() || parsed.password().is_some() {
        // Redact: the raw URL carries the credentials we are rejecting.
        return Err(format!(
            "base_url '{}' is not permitted: userinfo (user:pass@) is not allowed",
            redact_url(&parsed)
        ));
    }

    let host = parsed.host_str().unwrap_or("");
    let permitted = match parsed.scheme() {
        "https" => true,
        // Exact host match only — no subdomains/suffixes.
        "http" => host == "localhost" || host == "127.0.0.1",
        _ => false,
    };

    if permitted {
        Ok(())
    } else {
        Err(format!(
            "base_url '{}' is not permitted: must be https://, or http://localhost / http://127.0.0.1 for tests",
            redact_url(&parsed)
        ))
    }
}

/// Whether the ambient API key may be sent to `base_url`: the hosted endpoint's
/// exact origin, or loopback.
fn may_receive_env_key(base_url: &str) -> bool {
    let (Ok(url), Ok(hosted)) = (url::Url::parse(base_url), url::Url::parse(NOUS_BASE_URL)) else {
        return false;
    };
    url.origin() == hosted.origin() || is_loopback(base_url)
}

fn is_loopback(base_url: &str) -> bool {
    url::Url::parse(base_url)
        .is_ok_and(|u| matches!(u.host_str(), Some("localhost" | "127.0.0.1")))
}

/// Map an internal [`MessageRole`] to the Nous/OpenAI wire role string.
fn role_str(role: &MessageRole) -> &'static str {
    match role {
        MessageRole::System => "system",
        MessageRole::User => "user",
        MessageRole::Assistant => "assistant",
    }
}

/// Build the `/chat/completions` request body. `max_tokens` is clamped into the
/// API's accepted `1..=32000` window — this never *raises* the caller's output
/// budget, only caps it to what the API will accept.
fn build_chat_body(req: &GenerationRequest) -> serde_json::Value {
    let max_tokens = req.max_output_tokens.clamp(1, MAX_TOKENS_CEILING);
    let messages: Vec<serde_json::Value> = req
        .messages
        .iter()
        .map(|m| serde_json::json!({ "role": role_str(&m.role), "content": m.content }))
        .collect();
    serde_json::json!({
        "model": req.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": false,
    })
}

/// The text of `body`, with a demand for JSON of the shape `schema` if there is one. The
/// schema goes in as it is: a [`serde_json::Value`] would sort its fields, and models
/// fill them in in the order given.
fn with_schema(body: serde_json::Value, schema: Option<&str>) -> Result<String, ProviderError> {
    let mut text = body.to_string();
    if let Some(schema) = schema {
        if !serde_json::from_str::<serde_json::Value>(schema).is_ok_and(|s| s.is_object()) {
            return Err(ProviderError::Provider("the schema is not a JSON object".into()));
        }
        text.pop();
        text.push_str(&format!(
            r#","response_format":{{"type":"json_schema","json_schema":{{"name":"reply","strict":true,"schema":{schema}}}}}}}"#
        ));
    }
    Ok(text)
}

/// Map an HTTP status to a [`ProviderError`], or `None` for success (`2xx`).
/// Error messages are opaque — no response body is ever echoed (finding 021).
/// A `3xx` is an error here: redirects are deliberately disabled (SSRF guard), so
/// an unexpected redirect must surface rather than fall through to a decode failure.
fn map_status(status: u16) -> Option<ProviderError> {
    match status {
        200..=299 => None,
        // 401 invalid/blocked/out-of-funds key; 403 revoked/forbidden — both credential issues.
        401 | 403 => Some(ProviderError::Unauthorized),
        429 => Some(ProviderError::RateLimited),
        // Nous returns 402 for the (unsupported) x402 Solana payment flow when no key is sent.
        402 => Some(ProviderError::Provider(
            "payment required (x402 not supported)".into(),
        )),
        300..=399 => Some(ProviderError::Provider(format!(
            "unexpected redirect (HTTP {status})"
        ))),
        s => Some(ProviderError::Provider(format!("server returned HTTP {s}"))),
    }
}

/// Parse a chat-completion response into the core [`GenerationResponse`].
///
/// The Nous `usage` object is not part of the published OpenAPI spec, so it is
/// read defensively: missing token counts default to 0 and never error. Cost is
/// computed from the built-in pricing table when the model is recognised.
fn parse_chat_response(
    json: &serde_json::Value,
    model: &ModelId,
) -> Result<GenerationResponse, ProviderError> {
    let content = json
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .ok_or_else(|| ProviderError::Provider("malformed response from provider".into()))?;

    let usage_obj = json.get("usage");
    let input_tokens = usage_obj
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let output_tokens = usage_obj
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let cost = cost_for(input_tokens, output_tokens, model);
    let usage = Usage { input_tokens, output_tokens, cost };

    let clean = strip_control(content);
    Ok(GenerationResponse { content: vec![ContentBlock::Text(clean)], usage })
}

/// Built-in Hermes pricing in **USD per 1,000,000 tokens** `(input, output)`.
/// `None` for any model not in the table — cost is then reported as `None`.
///
/// Matched on the specific canonical substrings (which appear in both the native
/// names like `Hermes-4-405B` and the OpenRouter slugs like
/// `nousresearch/hermes-4-405b`), so an id that merely contains a stray `"70b"`
/// or `"405b"` token is not mis-priced, and an unknown future size falls through
/// to `None` (no cost) rather than a wrong cost.
fn price_per_million(model: &ModelId) -> Option<(f64, f64)> {
    let m = model.to_lowercase();
    if m.contains("hermes-4-405b") {
        Some((0.09, 0.37))
    } else if m.contains("hermes-4-70b") {
        Some((0.05, 0.20))
    } else {
        None
    }
}

/// Compute the [`Money`] cost of a call from token counts and the model's pricing.
fn cost_for(input_tokens: u64, output_tokens: u64, model: &ModelId) -> Option<Money> {
    let (in_per_m, out_per_m) = price_per_million(model)?;
    let dollars = (input_tokens as f64) * in_per_m / 1_000_000.0
        + (output_tokens as f64) * out_per_m / 1_000_000.0;
    Some(Money::usd(dollars))
}

/// Parse the `GET /v1/models` catalog (OpenRouter-shaped `data[]`) into
/// [`ModelDescriptor`]s, reading per-token `pricing.{prompt,completion}` (USD/token).
fn parse_models(json: &serde_json::Value) -> Vec<ModelDescriptor> {
    let Some(data) = json.get("data").and_then(|d| d.as_array()) else {
        return vec![];
    };
    data.iter()
        .filter_map(|m| {
            let id = m.get("id").and_then(|v| v.as_str())?.to_string();
            let pricing = m.get("pricing");
            let per_token = |field: &str| -> Option<Money> {
                let dollars = pricing.and_then(|p| p.get(field)).and_then(price_field_to_f64)?;
                let money = Money::usd(dollars);
                // Per-single-token prices are typically below one microdollar (Money's
                // granularity). Report None rather than a misleading $0.00 in that case;
                // the per-call cost in `generate()` is computed at per-million scale and
                // stays accurate.
                (money.amount_microdollars > 0).then_some(money)
            };
            let description = m
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            Some(ModelDescriptor {
                id,
                description,
                cost_per_input_token: per_token("prompt"),
                cost_per_output_token: per_token("completion"),
                context_tokens: m.get("context_length").and_then(|n| n.as_u64()).and_then(|n| u32::try_from(n).ok()),
                price: pricing.and_then(listed_price),
                in_plan: false,
            })
        })
        .collect()
}

/// The price for a million tokens, from the `pricing` of a model in the catalog.
fn listed_price(pricing: &serde_json::Value) -> Option<Price> {
    let per_million = |field: &str| {
        let dollars = pricing.get(field).and_then(price_field_to_f64)? * 1_000_000.0;
        // Without the noise of the multiplication.
        Some((dollars * 1e6).round() / 1e6)
    };
    let price = Price::per_million(per_million("prompt")?, per_million("completion")?)?;
    let steps = pricing.get("overrides").and_then(|o| o.as_array()).into_iter().flatten();
    Some(Price { more_above: steps.filter_map(|o| o.get("min_prompt_tokens")?.as_u64()).min(), ..price })
}

/// OpenRouter pricing values arrive as strings (e.g. `"0.0000000900"`); accept
/// either a JSON string or number.
fn price_field_to_f64(v: &serde_json::Value) -> Option<f64> {
    if let Some(s) = v.as_str() {
        s.parse::<f64>().ok()
    } else {
        v.as_f64()
    }
}

/// Strip ANSI escape sequences and control characters (preserving `\n`, `\r`, `\t`)
/// from provider output, preventing terminal-injection from a compromised provider
/// (cf. Ollama finding 007). Re-exported from `wyrtloom-core` so every plugin
/// applies the same audited logic rather than vendoring a copy.
pub use wyrtloom_core::util::strip_control;

#[cfg(test)]
mod tests {
    use super::*;
    use wyrtloom_core::provider::Message;

    fn req(model: &str, max: u32) -> GenerationRequest {
        GenerationRequest {
            messages: vec![Message::system("be terse"), Message::user("hello")],
            max_output_tokens: max,
            model: model.to_string(),
        }
    }

    // 1 — base URL validation (SSRF guard)
    #[test]
    fn https_base_url_is_accepted() {
        assert!(validate_base_url(NOUS_BASE_URL).is_ok());
        assert!(validate_base_url("https://example.com/v1").is_ok());
    }

    #[test]
    fn localhost_base_url_is_accepted_for_tests() {
        assert!(validate_base_url("http://localhost:8080/v1").is_ok());
        assert!(validate_base_url("http://127.0.0.1:8080/v1").is_ok());
    }

    #[test]
    fn plain_http_public_base_url_is_rejected() {
        assert!(validate_base_url("http://evil.example.com/v1").is_err());
        assert!(validate_base_url("ftp://example.com").is_err());
    }

    #[test]
    fn ssrf_bypass_strings_are_rejected() {
        // These all pass a naive `starts_with` allowlist but must be rejected by
        // real URL parsing: userinfo, subdomain, and suffix tricks respectively.
        assert!(
            validate_base_url("http://localhost@evil.com").is_err(),
            "userinfo bypass must be rejected"
        );
        assert!(
            validate_base_url("http://localhost.evil.com").is_err(),
            "subdomain bypass must be rejected"
        );
        assert!(
            validate_base_url("http://127.0.0.1.evil/").is_err(),
            "suffix bypass must be rejected"
        );
        // userinfo on an otherwise-https URL is also rejected.
        assert!(validate_base_url("https://user:pass@example.com/v1").is_err());
    }

    #[test]
    fn rejection_error_does_not_leak_password() {
        // A base_url carrying userinfo must be rejected, and the resulting error
        // message must NOT echo the password (finding: SSRF rejection leaked it).
        let err = validate_base_url("https://user:secret@host/v1")
            .expect_err("userinfo URL must be rejected");
        assert!(
            !err.contains("secret"),
            "rejection error leaked the password: {err}"
        );
        // The actual userinfo segment (`user:secret@`) must not surface; the host
        // alone is fine. (The fixed explanatory text "(user:pass@)" is not userinfo.)
        assert!(
            !err.contains("user:secret"),
            "rejection error leaked userinfo: {err}"
        );
    }

    #[test]
    fn legitimate_base_urls_remain_accepted() {
        assert!(validate_base_url("https://inference-api.nousresearch.com/v1").is_ok());
        assert!(validate_base_url("http://localhost:8080/v1").is_ok());
    }

    #[test]
    fn empty_api_key_is_rejected() {
        assert!(NousProvider::new("   ", NOUS_BASE_URL).is_err());
        assert!(NousProvider::new("sk-real", NOUS_BASE_URL).is_ok());
    }

    // 2 — from_env missing key
    #[test]
    fn from_env_errors_without_key() {
        // The test process does not set NOUS_API_KEY.
        std::env::remove_var(API_KEY_ENV);
        assert!(NousProvider::from_env().is_err());
    }

    // 3 — unreachable host yields a Transport error (no live server needed)
    #[test]
    fn generate_against_unreachable_host_is_transport_error() {
        let p = NousProvider::new("sk-test", "https://127.0.0.1:19999/v1").unwrap();
        let err = p.generate(req("Hermes-4-405B", 16)).unwrap_err();
        assert!(matches!(err, ProviderError::Transport(_)), "got {err:?}");
    }

    #[test]
    fn the_cost_of_other_models_comes_from_the_list() {
        let p = NousProvider::new("sk-test", "https://127.0.0.1:19999/v1").unwrap();
        let usage = |input_tokens| Usage { input_tokens, output_tokens: 1000, cost: None };
        assert_eq!(p.listed_cost("a/m", &usage(1000)), None, "nothing answers there");
        let price = Price { input: 4.0, output: 20.0, more_above: Some(200_000) };
        *p.prices.lock().unwrap() = Some([("a/m".to_string(), price)].into());
        assert_eq!(p.listed_cost("a/m", &usage(1000)), Some(Money::usd(0.024)));
        assert_eq!(p.listed_cost("a/m", &usage(200_000)), None, "it costs more than the listed price");
        assert_eq!(p.listed_cost("b/m", &usage(1000)), None);
        assert!(matches!(p.failure(402), Some(ProviderError::UsedUp)));
    }

    // 4 — status mapping + opacity
    #[test]
    fn status_mapping_is_correct() {
        assert!(map_status(200).is_none());
        assert!(map_status(204).is_none());
        assert!(matches!(map_status(401), Some(ProviderError::Unauthorized)));
        assert!(matches!(map_status(403), Some(ProviderError::Unauthorized)));
        assert!(matches!(map_status(429), Some(ProviderError::RateLimited)));
        assert!(matches!(map_status(402), Some(ProviderError::Provider(_))));
        // 3xx is an error (redirects disabled), not a silent success.
        assert!(matches!(map_status(302), Some(ProviderError::Provider(_))));
        match map_status(500) {
            Some(ProviderError::Provider(m)) => assert_eq!(m, "server returned HTTP 500"),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn error_messages_do_not_leak_bodies() {
        // No mapped error should echo a response body — only status/category text.
        for code in [400u16, 403, 418, 500, 503] {
            if let Some(ProviderError::Provider(m)) = map_status(code) {
                assert!(m.starts_with("server returned HTTP") || m.contains("payment required"));
            }
        }
    }

    // 4b — response body cap (memory-DoS guard)
    #[test]
    fn response_body_cap_is_sane() {
        // The cap is enforced in read_bounded_body; assert it is a meaningful,
        // non-zero bound well above a normal response and at the documented 8 MiB.
        assert_eq!(MAX_RESPONSE_BYTES, 8 * 1024 * 1024);
    }

    // 5 — request body construction
    #[test]
    fn build_body_maps_roles_and_disables_stream() {
        let body = build_chat_body(&req("Hermes-4-70B", 100));
        assert_eq!(body["model"], "Hermes-4-70B");
        assert_eq!(body["stream"], false);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"], "hello");
    }

    #[test]
    fn build_body_clamps_max_tokens_to_api_ceiling() {
        assert_eq!(
            build_chat_body(&req("Hermes-4-70B", 999_999))["max_tokens"],
            MAX_TOKENS_CEILING
        );
        assert_eq!(build_chat_body(&req("Hermes-4-70B", 256))["max_tokens"], 256);
        assert_eq!(build_chat_body(&req("Hermes-4-70B", 1))["max_tokens"], 1);
    }

    #[test]
    fn generate_rejects_zero_output_budget() {
        // A zero budget is rejected before any network call (uses BudgetExceeded).
        let p = NousProvider::new("sk-test", NOUS_BASE_URL).unwrap();
        let err = p.generate(req("Hermes-4-405B", 0)).unwrap_err();
        assert!(matches!(err, ProviderError::BudgetExceeded), "got {err:?}");
    }

    // 6 — happy-path response parsing with usage + cost
    #[test]
    fn parse_response_extracts_text_usage_and_cost() {
        let json = serde_json::json!({
            "choices": [ { "index": 0, "message": { "role": "assistant", "content": "hi there" }, "finish_reason": "stop" } ],
            "usage": { "prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000 }
        });
        let resp = parse_chat_response(&json, &"Hermes-4-405B".to_string()).unwrap();
        assert_eq!(resp.full_text(), "hi there");
        assert_eq!(resp.usage.input_tokens, 1_000_000);
        assert_eq!(resp.usage.output_tokens, 0);
        // 1M input tokens of 405B at $0.09/1M = $0.09 = 90_000 microdollars.
        assert_eq!(resp.usage.cost.unwrap().amount_microdollars, 90_000);
    }

    // 7 — usage absent degrades to zero/None
    #[test]
    fn parse_response_without_usage_defaults_to_zero() {
        let json = serde_json::json!({
            "choices": [ { "message": { "content": "ok" } } ]
        });
        let resp = parse_chat_response(&json, &"Hermes-4-405B".to_string()).unwrap();
        assert_eq!(resp.usage.input_tokens, 0);
        assert_eq!(resp.usage.output_tokens, 0);
        // Zero tokens still yields a $0.00 cost for a priced model.
        assert_eq!(resp.usage.cost.unwrap().amount_microdollars, 0);
    }

    #[test]
    fn parse_response_malformed_is_provider_error() {
        let json = serde_json::json!({ "choices": [] });
        assert!(matches!(
            parse_chat_response(&json, &"Hermes-4-70B".to_string()),
            Err(ProviderError::Provider(_))
        ));
    }

    // 8 — cost table
    #[test]
    fn cost_for_known_models_is_exact() {
        // 405B: 1M output tokens at $0.37/1M = 370_000 microdollars.
        assert_eq!(
            cost_for(0, 1_000_000, &"Hermes-4-405B".to_string()).unwrap().amount_microdollars,
            370_000
        );
        // 70B: 2M input at $0.05/1M = $0.10 = 100_000 microdollars.
        assert_eq!(
            cost_for(2_000_000, 0, &"hermes-4-70b".to_string()).unwrap().amount_microdollars,
            100_000
        );
    }

    #[test]
    fn cost_for_unknown_model_is_none() {
        assert!(cost_for(1000, 1000, &"gpt-4o".to_string()).is_none());
        assert!(cost_for(1000, 1000, &"moonshotai/kimi-k2".to_string()).is_none());
    }

    // 9 — output sanitisation
    #[test]
    fn strip_control_removes_ansi_keeps_whitespace() {
        assert_eq!(strip_control("\x1b[31mred\x1b[0m text"), "red text");
        assert_eq!(strip_control("line1\nline2\tcol\r\n"), "line1\nline2\tcol\r\n");
        assert_eq!(strip_control("bell\x07here"), "bellhere");
    }

    // 10 — models catalog parsing
    #[test]
    fn the_price_of_a_million_tokens_is_read() {
        let pricing = serde_json::json!({ "prompt": "0.0000040000", "completion": 0.00002, "overrides": [{ "min_prompt_tokens": 200000 }] });
        assert_eq!(listed_price(&pricing), Some(Price { input: 4.0, output: 20.0, more_above: Some(200000) }));
        let free = serde_json::json!({ "prompt": "0", "completion": "0" });
        assert_eq!(listed_price(&free), Price::per_million(0.0, 0.0));
        for odd in [serde_json::json!({ "prompt": "-1", "completion": "-1" }), serde_json::json!({ "prompt": "1" })] {
            assert_eq!(listed_price(&odd), None);
        }
    }

    #[test]
    fn parse_models_reads_ids_and_pricing() {
        let json = serde_json::json!({
            "data": [
                { "id": "nousresearch/hermes-4-405b", "name": "Hermes 4 405B", "context_length": 131072,
                  "pricing": { "prompt": "0.0000000900", "completion": "0.0000003700" } },
                { "id": "expensive/model", "name": "Pricey",
                  "pricing": { "prompt": "0.0000050000", "completion": "0.0000100000" } },
                { "id": "no-pricing-model" }
            ]
        });
        let models = parse_models(&json);
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].id, "nousresearch/hermes-4-405b");
        assert_eq!(models[0].description.as_deref(), Some("Hermes 4 405B"));
        // $0.00000009/token rounds below one microdollar → reported as None, not a fake $0.00.
        assert!(models[0].cost_per_input_token.is_none());
        // $0.000005/token = 5 microdollars — representable, so surfaced.
        assert_eq!(
            models[1].cost_per_input_token.as_ref().unwrap().amount_microdollars,
            5
        );
        assert_eq!(
            models[1].cost_per_output_token.as_ref().unwrap().amount_microdollars,
            10
        );
        assert!(models[2].cost_per_input_token.is_none());
    }

    #[test]
    fn env_key_is_only_paired_with_the_hosted_endpoint_or_loopback() {
        let key = || Some("sk-test".to_string());
        for ok in [
            NOUS_BASE_URL,
            "https://INFERENCE-API.nousresearch.com:443/v1",
            "http://127.0.0.1:8080/v1",
            "http://localhost:8080",
        ] {
            assert!(NousProvider::with_env_key(key(), ok).is_ok(), "{ok}");
        }
        for bad in [
            "https://evil.example/v1",
            "https://inference-api.nousresearch.com.evil.example/v1",
            "https://inference-api.nousresearch.com@evil.example/v1",
            "https://nousresearch.com/v1",
            "https://inference-api.nousresearch.com:8443/v1",
            "http://inference-api.nousresearch.com/v1",
            "not a url",
        ] {
            let err = NousProvider::with_env_key(key(), bad).err().expect(bad);
            assert!(!err.contains("sk-test"), "{err}");
        }
    }

    #[test]
    fn env_key_must_be_present_and_is_trimmed() {
        let err = NousProvider::with_env_key(None, NOUS_BASE_URL).err().unwrap();
        assert!(err.contains(API_KEY_ENV), "{err}");
        assert!(NousProvider::with_env_key(Some(" \n".into()), NOUS_BASE_URL).is_err());
        let p = NousProvider::with_env_key(Some("sk-test\n".into()), NOUS_BASE_URL).unwrap();
        assert_eq!(p.api_key.as_deref(), Some("sk-test"));
    }

    /// Answers one request with `status` and returns the provider and what was sent.
    fn one_answer(
        key: Option<&str>,
        status: &'static str,
        body: &'static str,
    ) -> (NousProvider, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut sent = String::new();
            let mut buf = [0; 4096];
            // The body is JSON and the last thing sent.
            while !sent.ends_with('}') {
                let n = conn.read(&mut buf).unwrap();
                assert!(n > 0, "request ended early: {sent}");
                sent.push_str(&String::from_utf8_lossy(&buf[..n]));
            }
            write!(conn, "HTTP/1.1 {status}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            sent.to_lowercase()
        });
        (NousProvider::with_env_key(key.map(String::from), &url).unwrap(), server)
    }

    /// Answers requests in turn with a status and [`REPLY`], and returns what was sent.
    fn answers(
        statuses: &'static [&'static str],
    ) -> (NousProvider, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            statuses
                .iter()
                .map(|status| {
                    let (mut conn, _) = listener.accept().unwrap();
                    let mut sent = String::new();
                    let mut buf = [0; 4096];
                    while !sent.ends_with('}') {
                        let n = conn.read(&mut buf).unwrap();
                        assert!(n > 0, "request ended early: {sent}");
                        sent.push_str(&String::from_utf8_lossy(&buf[..n]));
                    }
                    let len = REPLY.len();
                    write!(
                        conn,
                        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {len}\r\n\r\n{REPLY}"
                    )
                    .unwrap();
                    sent
                })
                .collect()
        });
        let provider = NousProvider::via_local_proxy(url).unwrap();
        // So that it does not ask this server for them.
        *provider.prices.lock().unwrap() = Some(HashMap::new());
        (provider, server)
    }

    #[test]
    fn a_shape_is_asked_for_until_a_model_refuses_it() {
        let schema = r#"{"type":"object","z":1,"a":2}"#;
        let (p, server) = answers(&["200 OK", "400 Bad Request", "200 OK", "200 OK", "200 OK"]);
        let ask = |model: &str| p.generate_json(req(model, 16), schema).unwrap().full_text();
        assert_eq!([ask("good"), ask("bad"), ask("bad"), ask("good")], ["hi"; 4]);
        let shaped: Vec<bool> = server.join().unwrap().iter().map(|s| s.contains(schema)).collect();
        assert_eq!(shaped, [true, true, false, false, true]);

        let body = with_schema(build_chat_body(&req("m", 1)), Some(schema)).unwrap();
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["response_format"]["json_schema"]["schema"]["a"], 2);
        assert!(with_schema(body, Some("{} , \"x\":{}")).is_err());
    }

    #[test]
    fn other_failures_are_not_taken_for_a_refused_shape() {
        let (p, server) = answers(&["429 Too Many Requests", "400 Bad Request", "400 Bad Request", "200 OK"]);
        let ask = || p.generate_json(req("m", 16), "{}");
        assert!(matches!(ask(), Err(ProviderError::RateLimited)));
        assert!(ask().is_err(), "it fails without the shape too");
        assert!(ask().is_ok());
        assert!(server.join().unwrap()[3].contains("response_format"));
    }

    const REPLY: &str = r#"{"choices":[{"message":{"content":"hi"}}]}"#;

    #[test]
    fn a_local_proxy_is_used_without_a_key() {
        let (p, server) = one_answer(None, "200 OK", REPLY);
        assert_eq!(p.generate(req("Hermes-4-70B", 16)).unwrap().full_text(), "hi");
        let sent = server.join().unwrap();
        assert!(sent.starts_with("post /v1/chat/completions"), "{sent}");
        assert!(!sent.contains("authorization"), "{sent}");

        let (p, server) = one_answer(Some("sk-test"), "200 OK", REPLY);
        p.generate(req("Hermes-4-70B", 16)).unwrap();
        assert!(server.join().unwrap().contains("authorization: bearer sk-test"));
    }

    #[test]
    fn only_loopback_may_go_without_a_key() {
        for bad in [NOUS_BASE_URL, "https://evil.example/v1", "http://localhost.evil.example/v1"] {
            assert!(NousProvider::via_local_proxy(bad).is_err(), "{bad}");
            assert!(NousProvider::with_env_key(None, bad).is_err(), "{bad}");
        }
        // A key that is set but empty is a mistake, not a choice for the proxy.
        assert!(NousProvider::with_env_key(Some(" ".into()), "http://127.0.0.1:8645/v1").is_err());
    }

    #[test]
    fn a_signed_out_proxy_says_what_to_do_and_leaks_nothing() {
        let body = r#"{"error":{"message":"secret detail"}}"#;
        let (p, server) = one_answer(None, "401 Unauthorized", body);
        let err = p.generate(req("Hermes-4-70B", 16)).unwrap_err().to_string();
        server.join().unwrap();
        assert!(err.contains("hermes auth add nous") && !err.contains("secret"), "{err}");

        let (p, server) = one_answer(Some("sk-test"), "401 Unauthorized", body);
        let err = p.generate(req("Hermes-4-70B", 16)).unwrap_err();
        server.join().unwrap();
        assert!(matches!(err, ProviderError::Unauthorized), "{err}");
    }

    #[test]
    fn longer_replies_are_waited_for_longer_but_not_forever() {
        assert_eq!(patience(0).as_secs(), 30);
        assert_eq!(patience(8192).as_secs(), 439);
        assert_eq!(patience(u32::MAX), patience(MAX_WAIT_TOKENS));
    }
}
