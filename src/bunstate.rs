//! A piece of state the Bun server keeps (server-ts/src/internal.ts) and this server works on: read whole at start, sent
//! whole after each change, in order, by one task (only the newest of what waits goes; a failed send is tried again with
//! the newest). For state of a few rows where a change lost to a crash costs little (a sign-in again); money waits for
//! each write instead (credits.rs).

use serde::{de::DeserializeOwned, Serialize};
use std::time::Duration;

/// The Bun server: where it is and the key it's asked with (scripts/start.sh starts both).
#[derive(Clone)]
pub struct Bun {
    http: reqwest::Client,
    base: String,
    key: String,
    /// The server's runtime, for the calls code with no `.await` waits for (`get_now`, `put_now`).
    rt: tokio::runtime::Handle,
}

impl Bun {
    /// From inside the server's runtime.
    pub fn new(base: &str, key: &str) -> anyhow::Result<Bun> {
        Ok(Bun {
            http: reqwest::Client::builder().timeout(Duration::from_secs(10)).build()?,
            base: base.trim_end_matches('/').to_string(),
            key: key.to_string(),
            rt: tokio::runtime::Handle::current(),
        })
    }

    /// `ask` waited for: inside the server's runtime without holding its other work, or from a plain thread.
    fn wait<T>(&self, ask: impl std::future::Future<Output = anyhow::Result<T>>) -> anyhow::Result<T> {
        if tokio::runtime::Handle::try_current().is_ok() { tokio::task::block_in_place(|| self.rt.block_on(ask)) } else { self.rt.block_on(ask) }
    }

    /// `path`'s state now, waited for.
    pub fn get_now<T: DeserializeOwned>(&self, path: &str) -> anyhow::Result<T> {
        self.wait(async { Ok(self.http.get(self.url(path)).header("x-capikoma-internal", &self.key).send().await?.error_for_status()?.json::<T>().await?) })
    }

    /// `path`'s state replaced by `v`, waited for.
    pub fn put_now<T: Serialize>(&self, path: &str, v: &T) -> anyhow::Result<()> {
        self.wait(async {
            self.http.put(self.url(path)).header("x-capikoma-internal", &self.key).json(v).send().await?.error_for_status()?;
            Ok(())
        })
    }

    fn url(&self, path: &str) -> String {
        format!("{}/internal/{path}", self.base)
    }

    /// `path`'s state, waiting up to a minute for the Bun server to be up.
    pub async fn load<T: DeserializeOwned>(&self, path: &str) -> anyhow::Result<T> {
        let mut last = String::new();
        for _ in 0..120 {
            match self.http.get(self.url(path)).header("x-capikoma-internal", &self.key).send().await.and_then(reqwest::Response::error_for_status) {
                Ok(r) => match r.json::<T>().await {
                    Ok(v) => return Ok(v),
                    Err(e) => last = e.to_string(),
                },
                Err(e) => last = e.to_string(),
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        anyhow::bail!("the Bun server didn't give {path}: {last}")
    }

    /// The task that sends `path`'s state whole after each change; -> where the changes go.
    pub fn writer<T: Serialize + Send + 'static>(&self, path: &'static str) -> tokio::sync::mpsc::UnboundedSender<T> {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<T>();
        let bun = self.clone();
        tokio::spawn(async move {
            while let Some(mut v) = rx.recv().await {
                while let Ok(newer) = rx.try_recv() {
                    v = newer;
                }
                loop {
                    match bun.http.put(bun.url(path)).header("x-capikoma-internal", &bun.key).json(&v).send().await.and_then(reqwest::Response::error_for_status) {
                        Ok(_) => break,
                        Err(e) => {
                            tracing::error!("{path} to the Bun server: {e}; again in 2 s");
                            tokio::time::sleep(Duration::from_secs(2)).await;
                            while let Ok(newer) = rx.try_recv() {
                                v = newer;
                            }
                        }
                    }
                }
            }
        });
        tx
    }
}
