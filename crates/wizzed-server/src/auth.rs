//! Pluggable identity & authentication abstraction for `wizzed-server`.
//!
//! All game simulation, WebSocket sessions, and SQLite account storage are keyed
//! strictly by an opaque [`AuthenticatedUser::account_id`] string (for example:
//! `"cf:alice@example.com"`, `"dev:local-wizard"`, `"jwt:sub-1234"`, or
//! `"acct:usr_9f8e7d"`).
//!
//! # Dropping in a Standalone Login / Account Server Later
//!
//! To migrate from Cloudflare Access to a standalone auth server without touching
//! `wizzed-sim`, the WebSocket handlers, or the SQLite schema, implement
//! [`IdentityProvider`] and swap the `Arc<dyn IdentityProvider>` wired into
//! `AppState` in `main.rs`:
//!
//! ```ignore
//! // Example 1: JWT Bearer validation against an external auth server / JWKS
//! pub struct JwtBearerProvider {
//!     pub verifier: MyJwtVerifier,
//! }
//!
//! impl IdentityProvider for JwtBearerProvider {
//!     fn authenticate(
//!         &self,
//!         headers: &HeaderMap,
//!         _query_guest: Option<&str>,
//!     ) -> Result<AuthenticatedUser, String> {
//!         let raw = headers
//!             .get(axum::http::header::AUTHORIZATION)
//!             .and_then(|v| v.to_str().ok())
//!             .and_then(|s| s.strip_prefix("Bearer "))
//!             .ok_or_else(|| "Missing Bearer token".to_string())?;
//!         let claims = self.verifier.verify(raw)?;
//!         Ok(AuthenticatedUser {
//!             account_id: format!("jwt:{}", claims.sub),
//!             display_name: sanitize_display_name(&claims.preferred_username),
//!             email: claims.email,
//!         })
//!     }
//! }
//!
//! // Example 2: External session cookie / opaque token validated via account service
//! pub struct ExternalSessionProvider {
//!     pub cookie_name: String,
//!     pub secret_key: Vec<u8>,
//! }
//! ```

use std::future::Future;
use std::pin::Pin;

use axum::http::HeaderMap;

pub const CF_ACCESS_EMAIL_HEADER: &str = "cf-access-authenticated-user-email";
pub const DEV_USER_HEADER: &str = "x-wizzed-dev-user";
pub const MAX_DISPLAY_NAME_LEN: usize = 24;

/// Normalized authenticated identity returned by any [`IdentityProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedUser {
    /// Opaque stable account primary key (namespaced by provider, e.g. `"cf:..."`, `"dev:..."`).
    pub account_id: String,
    /// Initial/default display name derived from the identity provider.
    pub display_name: String,
    /// Optional email address associated with the identity, if supplied by the provider.
    pub email: Option<String>,
}

/// Pluggable authentication boundary used by HTTP API and WebSocket handlers.
///
/// Synchronous providers implement [`IdentityProvider::authenticate`]. Future
/// standalone login / JWKS / external session providers that need async I/O can
/// override [`IdentityProvider::authenticate_async`] directly without changing
/// any HTTP or WebSocket handler.
pub trait IdentityProvider: Send + Sync {
    fn authenticate(
        &self,
        headers: &HeaderMap,
        query_guest: Option<&str>,
    ) -> Result<AuthenticatedUser, String>;

    fn authenticate_async<'a>(
        &'a self,
        headers: &'a HeaderMap,
        query_guest: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = Result<AuthenticatedUser, String>> + Send + 'a>> {
        let res = self.authenticate(headers, query_guest);
        Box::pin(async move { res })
    }
}

/// Deterministic local/development identity provider.
///
/// Resolves identity in priority order:
/// 1. `?guest=<id>` query parameter
/// 2. `X-Wizzed-Dev-User` request header
/// 3. Default `"local-wizard"` (`account_id = "dev:local-wizard"`)
#[derive(Debug, Clone, Default)]
pub struct DevGuestProvider;

impl DevGuestProvider {
    pub fn new() -> Self {
        Self
    }
}

impl IdentityProvider for DevGuestProvider {
    fn authenticate(
        &self,
        headers: &HeaderMap,
        query_guest: Option<&str>,
    ) -> Result<AuthenticatedUser, String> {
        let from_query = query_guest.map(str::trim).filter(|s| !s.is_empty());
        let from_header = headers
            .get(DEV_USER_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let raw_id = from_query.or(from_header).unwrap_or("local-wizard");
        let stripped = raw_id.strip_prefix("dev:").unwrap_or(raw_id);
        let slug = sanitize_id_slug(stripped);
        let account_id = if slug.is_empty() {
            "dev:local-wizard".to_string()
        } else {
            format!("dev:{slug}")
        };

        let display_name = if stripped.eq_ignore_ascii_case("local-wizard") || slug.is_empty() {
            "Local Wizard".to_string()
        } else {
            sanitize_display_name(stripped)
        };

        Ok(AuthenticatedUser {
            account_id,
            display_name,
            email: None,
        })
    }
}

/// Production Cloudflare Access identity provider with optional local dev fallback.
///
/// Reads `Cf-Access-Authenticated-User-Email` and produces an opaque account ID
/// `cf:<lowercased-email>` with a default display name derived from the local
/// part of the email address.
///
/// When the Cloudflare header is absent and `allow_dev_fallback` is enabled
/// (controlled by `WIZZED_ALLOW_DEV_AUTH`, defaulting to `true` for local testing),
/// authentication delegates cleanly to [`DevGuestProvider`].
#[derive(Debug, Clone)]
pub struct CloudflareAccessProvider {
    allow_dev_fallback: bool,
    dev_fallback: DevGuestProvider,
}

impl CloudflareAccessProvider {
    pub fn new(allow_dev_fallback: bool) -> Self {
        Self {
            allow_dev_fallback,
            dev_fallback: DevGuestProvider::new(),
        }
    }

    /// Constructs from `WIZZED_ALLOW_DEV_AUTH` (defaults to `true` when unset).
    /// Set `WIZZED_ALLOW_DEV_AUTH=0` or `false` to strictly require Cloudflare Access.
    pub fn from_env() -> Self {
        let allow_dev_fallback = match std::env::var("WIZZED_ALLOW_DEV_AUTH") {
            Ok(val) => {
                let v = val.trim().to_ascii_lowercase();
                !matches!(v.as_str(), "0" | "false" | "no" | "off")
            }
            Err(_) => true,
        };
        Self::new(allow_dev_fallback)
    }

    pub fn allows_dev_fallback(&self) -> bool {
        self.allow_dev_fallback
    }
}

impl IdentityProvider for CloudflareAccessProvider {
    fn authenticate(
        &self,
        headers: &HeaderMap,
        query_guest: Option<&str>,
    ) -> Result<AuthenticatedUser, String> {
        if let Some(raw_email) = headers
            .get(CF_ACCESS_EMAIL_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let email = raw_email.to_ascii_lowercase();
            let local_part = email.split('@').next().unwrap_or(&email);
            let display_name = derive_name_from_email_local(local_part);
            return Ok(AuthenticatedUser {
                account_id: format!("cf:{email}"),
                display_name,
                email: Some(email),
            });
        }

        if self.allow_dev_fallback {
            return self.dev_fallback.authenticate(headers, query_guest);
        }

        Err("Unauthorized: missing Cf-Access-Authenticated-User-Email header".to_string())
    }
}

/// Sanitizes a user-provided display name: strips control characters, collapses
/// whitespace, trims, and limits to [`MAX_DISPLAY_NAME_LEN`] characters.
pub fn sanitize_display_name(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_space = true;

    for ch in raw.chars() {
        if ch.is_control() {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
        if out.chars().count() >= MAX_DISPLAY_NAME_LEN {
            break;
        }
    }

    let trimmed = out.trim();
    if trimmed.is_empty() {
        "Wizard".to_string()
    } else {
        trimmed.to_string()
    }
}

fn sanitize_id_slug(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() && !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
        if out.len() >= 48 {
            break;
        }
    }
    out.trim_matches('-').to_string()
}

fn derive_name_from_email_local(local_part: &str) -> String {
    let readable = local_part.replace(['.', '_', '-'], " ");
    let mut titled = String::new();
    for (idx, word) in readable.split_whitespace().enumerate() {
        if idx > 0 {
            titled.push(' ');
        }
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            for upper in first.to_uppercase() {
                titled.push(upper);
            }
            titled.push_str(chars.as_str());
        }
    }
    sanitize_display_name(&titled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn cloudflare_header_takes_precedence() {
        let provider = CloudflareAccessProvider::new(true);
        let mut headers = HeaderMap::new();
        headers.insert(
            CF_ACCESS_EMAIL_HEADER,
            HeaderValue::from_static("Alice.Smith@Example.COM"),
        );

        let user = provider.authenticate(&headers, Some("bob")).unwrap();
        assert_eq!(user.account_id, "cf:alice.smith@example.com");
        assert_eq!(user.display_name, "Alice Smith");
        assert_eq!(user.email.as_deref(), Some("alice.smith@example.com"));
    }

    #[test]
    fn dev_fallback_priority_query_then_header_then_default() {
        let provider = CloudflareAccessProvider::new(true);
        let mut headers = HeaderMap::new();
        headers.insert(DEV_USER_HEADER, HeaderValue::from_static("Merlin"));

        let from_query = provider.authenticate(&headers, Some("Gandalf")).unwrap();
        assert_eq!(from_query.account_id, "dev:gandalf");
        assert_eq!(from_query.display_name, "Gandalf");

        let from_header = provider.authenticate(&headers, None).unwrap();
        assert_eq!(from_header.account_id, "dev:merlin");
        assert_eq!(from_header.display_name, "Merlin");

        let from_default = provider.authenticate(&HeaderMap::new(), None).unwrap();
        assert_eq!(from_default.account_id, "dev:local-wizard");
        assert_eq!(from_default.display_name, "Local Wizard");
    }

    #[test]
    fn strict_mode_rejects_missing_cf_header() {
        let provider = CloudflareAccessProvider::new(false);
        let err = provider.authenticate(&HeaderMap::new(), Some("guest")).unwrap_err();
        assert!(err.contains("Cf-Access-Authenticated-User-Email"));
    }
}
