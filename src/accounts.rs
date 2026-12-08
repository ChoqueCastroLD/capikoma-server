//! Accounts: people sign in with their Capibara Traductor account (capibara.rs) or, with none, with a Capikoma code to
//! their email (the Bun server: server-ts/src/mailcode.ts). A Capibara row is found by its `capibara_id` and made by itself the first time, with
//! Capibara's username and avatar; who may do what comes from Capibara and from the person's Groups (groups.rs). An
//! email row has `capibara_id` 0 and its `email`. Sessions are a random token in an httpOnly cookie. The shared password stays the
//! administrator's way in (no account).
//!
//! They live in the Bun server's database (server-ts, `capikoma.db` in the state folder; its first start brings in the
//! accounts.json this server kept before, which stays as a backup).

use crate::store::now_ms;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use serde_json::json;
use std::sync::RwLock;
#[cfg(test)]
use std::sync::Mutex;

pub const SESSION_DAYS: u64 = 30;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct User {
    pub id: u64,
    /// Its account on Capibara Traductor: what signing in finds it by.
    #[serde(default)]
    pub capibara_id: i64,
    pub username: String,
    #[serde(default)]
    pub slug: Option<String>,
    #[serde(default)]
    pub image_url: Option<String>,
    /// The picture the person uploaded: when (ms), the version in its URL (`avatars/<id>.png` in the state folder).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub photo: Option<u64>,
    /// An account made with a Capikoma code (`capibara_id` 0): the email it signs in with.
    #[serde(default)]
    pub email: Option<String>,
    pub created: u64,
    #[serde(default)]
    pub last_seen: u64,
}

impl User {
    /// The name the work is signed with (history, jobs).
    pub fn handle(&self) -> String {
        self.slug.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| self.username.clone())
    }
    /// Where its picture is: the one uploaded (its version in the URL, so a new one shows at once), else the provider's
    /// through Capikoma (the page is cross-origin isolated: other sites' images need CORP); none: its initials.
    pub fn avatar(&self) -> Option<String> {
        match (self.photo, &self.image_url) {
            (Some(v), _) => Some(format!("api/avatar/{}?v={v}", self.id)),
            (None, Some(_)) => Some(format!("api/avatar/{}", self.id)),
            (None, None) => None,
        }
    }

    pub fn public(&self) -> serde_json::Value {
        let img = self.avatar();
        serde_json::json!({"id": self.id, "username": self.username, "slug": self.slug, "imageUrl": img, "created": self.created, "lastSeen": self.last_seen})
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Session {
    /// sha256 of the token, hex.
    hash: String,
    user: u64,
    exp: u64,
}

/// Everyone and every live session, as the server that owns them answers.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct All {
    #[serde(default)]
    users: Vec<User>,
    #[serde(default)]
    sessions: Vec<Session>,
}

#[cfg(test)]
#[derive(Deserialize)]
struct SignedIn {
    user: User,
    token: String,
}

/// Who keeps the accounts: the Bun server (server-ts, on this machine), asked over HTTP; in tests, this process.
enum Owner {
    Bun { http: reqwest::Client, base: String, key: String },
    #[cfg(test)]
    Here(Mutex<tests::Here>),
}

/// The accounts and sessions. The Bun server owns them (server-ts/src/accounts.ts, its database); this keeps a copy read
/// at start and kept up with every change made through here, so that reading (each request's session) asks nobody.
pub struct Accounts {
    copy: RwLock<All>,
    owner: Owner,
}

pub fn sha256_hex(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
pub fn random_token() -> String {
    let mut b = [0u8; 32];
    getrandom::getrandom(&mut b).expect("random");
    b.iter().map(|x| format!("{x:02x}")).collect()
}

impl Accounts {
    /// The Bun server at `base` (`http://127.0.0.1:7879`), asked with `key`: its accounts read, waiting up to a minute for
    /// it to be up (both start together).
    pub async fn connect(base: &str, key: &str) -> Result<Accounts> {
        let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(10)).build()?;
        let a = Accounts { copy: RwLock::default(), owner: Owner::Bun { http, base: base.trim_end_matches('/').to_string(), key: key.to_string() } };
        let mut last = None;
        for _ in 0..120 {
            match a.ask::<All>(reqwest::Method::GET, "", None).await {
                Ok(all) => {
                    tracing::info!("accounts from the Bun server: {} people, {} sessions", all.users.len(), all.sessions.len());
                    *a.copy.write().unwrap() = all;
                    return Ok(a);
                }
                Err(e) => last = Some(e),
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
        bail!("the Bun server didn't answer: {}", last.map(|e| e.to_string()).unwrap_or_default())
    }

    /// The copy read again from the owner: the Bun server changed accounts or sessions itself (a route it answers).
    pub async fn reload(&self) -> Result<()> {
        let all = self.ask::<All>(reqwest::Method::GET, "", None).await?;
        *self.copy.write().unwrap() = all;
        Ok(())
    }

    async fn ask<T: for<'de> Deserialize<'de>>(&self, method: reqwest::Method, path: &str, body: Option<serde_json::Value>) -> Result<T> {
        match &self.owner {
            Owner::Bun { http, base, key } => {
                let mut req = http.request(method, format!("{base}/internal/accounts{path}")).header("x-capikoma-internal", key);
                if let Some(b) = body {
                    req = req.json(&b);
                }
                let r = req.send().await?;
                let status = r.status();
                if !status.is_success() {
                    let said: serde_json::Value = r.json().await.unwrap_or_default();
                    bail!("{}", said["error"].as_str().map_or_else(|| format!("the accounts server answered {status}"), str::to_string));
                }
                Ok(r.json().await?)
            }
            #[cfg(test)]
            Owner::Here(h) => Ok(serde_json::from_value(h.lock().unwrap().answer(path, body.unwrap_or_default())?)?),
        }
    }

    /// A row as it is now, in the copy.
    fn keep(&self, u: &User) {
        let mut c = self.copy.write().unwrap();
        match c.users.iter_mut().find(|x| x.id == u.id) {
            Some(x) => *x = u.clone(),
            None => c.users.push(u.clone()),
        }
    }

    #[cfg(test)]
    fn keep_session(&self, u: &User, token: &str) {
        self.keep(u);
        let now = now_ms();
        let mut c = self.copy.write().unwrap();
        c.sessions.retain(|s| s.exp > now);
        c.sessions.push(Session { hash: sha256_hex(token.as_bytes()), user: u.id, exp: now + SESSION_DAYS * 86_400_000 });
    }

    #[cfg(test)]
    /// Signed in on Capibara: the row of that account (made the first time, with Capibara's username and avatar) and a new
    /// session token.
    pub async fn sign_in(&self, capibara_id: i64, username: &str, avatar: &str) -> Result<(User, String)> {
        if capibara_id == 0 {
            bail!("no account");
        }
        let s: SignedIn = self.ask(reqwest::Method::POST, "/sign-in", Some(json!({"capibara_id": capibara_id, "username": username, "avatar": avatar}))).await?;
        self.keep_session(&s.user, &s.token);
        Ok((s.user, s.token))
    }

    #[cfg(test)]
    /// Signed in with a Capikoma code to `email` (no Capibara account), `email` lowercased and checked.
    pub async fn sign_in_email(&self, email: &str) -> Result<(User, String)> {
        if !email.contains('@') {
            bail!("no email");
        }
        let s: SignedIn = self.ask(reqwest::Method::POST, "/sign-in-email", Some(json!({"email": email}))).await?;
        self.keep_session(&s.user, &s.token);
        Ok((s.user, s.token))
    }

    /// The account of a session token.
    pub fn by_token(&self, token: &str) -> Option<User> {
        let h = sha256_hex(token.as_bytes());
        let c = self.copy.read().unwrap();
        let s = c.sessions.iter().find(|s| s.hash == h && s.exp > now_ms())?;
        c.users.iter().find(|u| u.id == s.user).cloned()
    }

    #[cfg(test)]
    pub async fn sign_out(&self, token: &str) {
        let h = sha256_hex(token.as_bytes());
        self.copy.write().unwrap().sessions.retain(|s| s.hash != h);
        if let Err(e) = self.ask::<serde_json::Value>(reqwest::Method::POST, "/sign-out", Some(json!({"token": token}))).await {
            tracing::warn!("signing out at the accounts server: {e:#}");
        }
    }

    /// Every session of account `id` ends (Salir en todos los equipos); -> how many there were.
    pub async fn sign_out_all(&self, id: u64) -> usize {
        let here = {
            let mut c = self.copy.write().unwrap();
            let n = c.sessions.len();
            c.sessions.retain(|s| s.user != id);
            n - c.sessions.len()
        };
        match self.ask::<serde_json::Value>(reqwest::Method::POST, "/sign-out-all", Some(json!({"id": id}))).await {
            Ok(v) => v["gone"].as_u64().map_or(here, |n| n as usize),
            Err(e) => {
                tracing::warn!("signing out everywhere at the accounts server: {e:#}");
                here
            }
        }
    }

    /// The account's uploaded picture there (its version), or gone with the provider's too (`None`: the initials).
    pub async fn set_photo(&self, id: u64, version: Option<u64>) -> Result<User> {
        let u: User = self.ask(reqwest::Method::POST, "/photo", Some(json!({"id": id, "version": version}))).await?;
        self.keep(&u);
        Ok(u)
    }

    pub fn image_of(&self, id: u64) -> Option<String> {
        self.copy.read().unwrap().users.iter().find(|u| u.id == id).and_then(|u| u.image_url.clone())
    }

    pub fn list(&self) -> Vec<User> {
        let mut u = self.copy.read().unwrap().users.clone();
        u.sort_by_key(|x| std::cmp::Reverse(x.last_seen));
        u
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The accounts server's rules (server-ts/src/accounts.ts), in this process, for the tests.
    #[derive(Default)]
    pub(crate) struct Here {
        all: All,
    }

    impl Here {
        fn row(&mut self, find: impl Fn(&User) -> bool, make: impl FnOnce(u64) -> User) -> User {
            let now = now_ms();
            if let Some(u) = self.all.users.iter_mut().find(|u| find(u)) {
                u.last_seen = now;
                return u.clone();
            }
            let u = make(self.all.users.iter().map(|u| u.id).max().unwrap_or(0) + 1);
            self.all.users.push(u.clone());
            u
        }

        fn session(&mut self, user: User) -> serde_json::Value {
            let token = random_token();
            self.all.sessions.push(Session { hash: sha256_hex(token.as_bytes()), user: user.id, exp: now_ms() + SESSION_DAYS * 86_400_000 });
            json!({"user": user, "token": token})
        }

        pub(crate) fn answer(&mut self, path: &str, b: serde_json::Value) -> Result<serde_json::Value> {
            let now = now_ms();
            let name = |s: &str| s.chars().filter(|c| !c.is_control()).take(60).collect::<String>();
            Ok(match path {
                "" => serde_json::to_value(&self.all)?,
                "/sign-in" => {
                    let (id, n, a) = (b["capibara_id"].as_i64().unwrap_or(0), b["username"].as_str().unwrap_or(""), b["avatar"].as_str().unwrap_or(""));
                    let u = self.row(|u| u.capibara_id == id, |next| User { id: next, capibara_id: id, username: name(n), slug: None, image_url: Some(a.to_string()).filter(|a| a.starts_with("https://")), photo: None, email: None, created: now, last_seen: now });
                    self.session(u)
                }
                "/sign-in-email" => {
                    let e = b["email"].as_str().unwrap_or("").to_string();
                    let u = self.row(|u| u.capibara_id == 0 && u.email.as_deref() == Some(&e), |next| User { id: next, capibara_id: 0, username: name(e.split('@').next().unwrap_or("")), slug: None, image_url: None, photo: None, email: Some(e.clone()), created: now, last_seen: now });
                    self.session(u)
                }
                "/sign-out" => {
                    let h = sha256_hex(b["token"].as_str().unwrap_or("").as_bytes());
                    self.all.sessions.retain(|s| s.hash != h);
                    json!({"ok": true})
                }
                "/sign-out-all" => {
                    let id = b["id"].as_u64().unwrap_or(0);
                    let n = self.all.sessions.len();
                    self.all.sessions.retain(|s| s.user != id);
                    json!({"gone": n - self.all.sessions.len()})
                }
                "/photo" => {
                    let id = b["id"].as_u64().unwrap_or(0);
                    let Some(u) = self.all.users.iter_mut().find(|u| u.id == id) else { bail!("no such account") };
                    u.photo = b["version"].as_u64();
                    if u.photo.is_none() {
                        u.image_url = None;
                    }
                    serde_json::to_value(&*u)?
                }
                _ => bail!("no {path}"),
            })
        }
    }

    impl Accounts {
        /// The accounts kept in this process (the Bun server's rules): for the tests.
        pub fn here() -> Accounts {
            Accounts { copy: RwLock::default(), owner: Owner::Here(Mutex::new(Here::default())) }
        }
    }

    #[tokio::test]
    async fn the_row_is_found_by_capibara_id_and_made_the_first_time() {
        let a = Accounts::here();
        let (u, s1) = a.sign_in(123, "ana", "https://x/a.webp").await.unwrap();
        assert_eq!((u.capibara_id, u.username.as_str(), u.image_url.as_deref()), (123, "ana", Some("https://x/a.webp")));
        // (the next sign-in: the same row, its name not Capibara's new one, another session)
        let (again, s2) = a.sign_in(123, "otro", "https://x/b.webp").await.unwrap();
        assert_eq!((again.id, again.username.as_str()), (u.id, "ana"));
        assert_ne!(s1, s2);
        assert_eq!(a.by_token(&s1).unwrap().id, u.id);
        assert_eq!(a.by_token(&s2).unwrap().id, u.id);
        // (another Capibara account: another row, its sessions its own)
        let (other, s3) = a.sign_in(9, "ana", "").await.unwrap();
        assert_ne!(other.id, u.id);
        assert_eq!(other.image_url, None);
        assert_eq!(a.sign_out_all(u.id).await, 2);
        assert!(a.by_token(&s1).is_none() && a.by_token(&s2).is_none());
        assert_eq!(a.by_token(&s3).unwrap().username, "ana");
        assert!(a.sign_in(0, "x", "").await.is_err(), "no account behind it");
        a.sign_out(&s3).await;
        assert!(a.by_token(&s3).is_none());
    }
}
