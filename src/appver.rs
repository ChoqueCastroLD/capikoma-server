//! Which apps this server serves (docs/runbooks/canales.md, «La promesa de compatibilidad»): the one on Estable and
//! every newer one, `MIN_APP` the oldest. An older app is told to update where it comes in: its sign-in and its
//! session's check answer 426 with `UPDATE`, a sentence it shows as it comes.
//!
//! The app says its version in `x-capikoma-app` since 3.72.0; one that doesn't say it is taken for the last before
//! that. 3.50.0, the last on Estable with Capikoma's own accounts, signs in through routes that are gone: they answer
//! the same 426, and that app shows the sentence under its form (its `wording::with_name` keeps a server's «ya existe
//! …» as it comes, capitalized, with its full stop).

use crate::api::{err, ApiError};
use axum::extract::Request;
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

/// The oldest app served: the first that signs in with Capibara's accounts.
pub const MIN_APP: [u64; 3] = [3, 56, 0];
/// An app that doesn't say its version: the last before 3.72.0, the first that says it.
const UNSAID: [u64; 3] = [3, 71, 0];
pub const HEADER: &str = "x-capikoma-app";
/// What an app too old is told. Its first words are the ones 3.50.0 shows a server's sentence by.
pub const UPDATE: &str = "ya existe una versión nueva de Capikoma: descárgala en capichan.com/capikoma y vuelve a entrar";

/// `3.72.0` (and `3.72.0-beta`, `v3.72`) -> [3, 72, 0].
pub fn parse(v: &str) -> Option<[u64; 3]> {
    let mut parts = v.trim().trim_start_matches('v').split(['-', '+']).next()?.split('.').map(|p| p.parse::<u64>().ok());
    let major = parts.next()??;
    Some([major, parts.next().flatten().unwrap_or(0), parts.next().flatten().unwrap_or(0)])
}

/// Whether the app behind these headers is older than `min`.
pub fn too_old(h: &HeaderMap, min: [u64; 3]) -> bool {
    h.get(HEADER).and_then(|v| v.to_str().ok()).and_then(parse).unwrap_or(UNSAID) < min
}

pub fn refused() -> ApiError {
    err(StatusCode::UPGRADE_REQUIRED, UPDATE)
}

/// The way in and the session's check, refused to an app older than `MIN_APP`.
pub async fn gate(req: Request, next: Next) -> Response {
    if too_old(req.headers(), MIN_APP) {
        return refused().into_response();
    }
    next.run(req).await
}

/// The sign-in routes of the apps before Capibara's accounts (3.50.0 and older): update.
pub async fn old_sign_in() -> ApiError {
    refused()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn says(v: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(HEADER, v.parse().unwrap());
        h
    }

    #[test]
    fn versions_and_who_is_too_old() {
        assert_eq!(parse("3.72.0"), Some([3, 72, 0]));
        assert_eq!(parse("v3.72"), Some([3, 72, 0]));
        assert_eq!(parse("3.72.1-beta"), Some([3, 72, 1]));
        assert_eq!(parse("nueva"), None);
        assert!(!too_old(&says("3.72.0"), MIN_APP));
        assert!(!too_old(&says("3.56.0"), [3, 56, 0]));
        assert!(too_old(&says("3.55.9"), [3, 56, 0]));
        assert!(too_old(&says("3.72.0"), [3, 100, 0]), "by numbers, not by letters");
        // (no version said: an app from 3.56.0 to 3.71.0, served until the server asks for more than that)
        assert!(!too_old(&HeaderMap::new(), MIN_APP));
        assert!(too_old(&HeaderMap::new(), [3, 72, 0]));
        assert!(UPDATE.starts_with("ya existe "), "3.50.0 shows it as it comes only by these words");
    }
}
