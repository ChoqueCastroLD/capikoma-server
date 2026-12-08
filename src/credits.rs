//! Credits: each scan's Capikoma balance, its own and apart from the scan's earnings on Capibara Traductor. Every paid AI
//! call on a work (the translator, Relleno generativo, reading, checks, fonts, the agents, an outside image model) is
//! logged with its cost to us in the work's `.capikoma/ai-spend.jsonl`, tagged with the wallet of the work's scan,
//! `scan:<organizationId>`: that line, written the moment the call returns, is the charge (its cost times [`MARGIN`]),
//! whatever the answer was worth. Money comes in as grants in the ledger the Bun server keeps (server-ts/src/credits.ts; it
//! brought in the credits.jsonl kept before, a backup now): the top-ups a scan
//! sends from its earnings on Capibara (capibara.rs reads them, one grant each by its id) and an operator's adjustments
//! by hand (a refund is one of those). What is left = added − charged; below zero nothing new starts until a top-up.
//! Upscale and Manga LaMa run in the browser or on the person's PC and cost nothing.
//!
//! The spend lines of the translator before the switch carry `capibara` (paid on Capibara by `cobro`) and the other AI's
//! `studio` or `u:<account>`: none of those counts against a scan.

use crate::store::now_ms;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Mutex;

/// What we charge per dollar it costs us.
pub const MARGIN: f64 = 2.0;

/// The scan every work from before scans belongs to (Capibara Originals): `studio`'s credits go to it once.
pub const FIRST_SCAN: i64 = 201;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grant {
    pub at: u64,
    pub wallet: String,
    pub usd: f64,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub by: String,
    /// What makes it once: a top-up's `recarga:<id>`, a one-time step's own. None for an operator's.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub key: String,
}

impl Grant {
    /// A top-up from Capibara (not an operator's adjustment).
    pub fn is_recarga(&self) -> bool {
        self.key.starts_with("recarga:")
    }
}

/// A scan's wallet; a Group's (a negative scan id, groups.rs) is `group:<n>`.
pub fn scan_wallet(scan: i64) -> String {
    match crate::groups::group_of(scan) {
        Some(g) => format!("group:{g}"),
        None => format!("scan:{scan}"),
    }
}

pub fn scan_of_wallet(wallet: &str) -> Option<i64> {
    if let Some(g) = wallet.strip_prefix("group:") {
        return g.parse().ok().filter(|n: &u64| *n > 0).map(crate::groups::scan_id);
    }
    wallet.strip_prefix("scan:")?.parse().ok().filter(|n: &i64| *n > 0)
}

/// The wallet a work's paid AI charges: its scan's (`<work>/.capikoma/scan.json`). None: a work with no scan pays nothing,
/// so it starts nothing paid.
pub fn work_wallet(root: &Path, project: &str) -> Option<String> {
    crate::capibara::read_work_scan(&root.join(project)).or_else(|| crate::capibara::read_work_scan(&root.join("_archived").join(project))).map(scan_wallet)
}

/// Who pays a paid thing: the work's scan's wallet and the person who started it (their handle, for the scan's billing).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Payer {
    pub wallet: String,
    pub scan: i64,
    /// The scan's name, as the person reads it ("del saldo de Capikoma de Capibara Originals").
    pub scan_name: String,
    pub who: String,
}

/// Who keeps the ledger: the Bun server (server-ts/src/credits.ts), asked over HTTP and waited for; in tests, this process.
enum Owner {
    Bun { http: reqwest::Client, base: String, key: String, rt: tokio::runtime::Handle },
    #[cfg(test)]
    Here,
}

/// The balances' ledger. The Bun server keeps it; this keeps a copy, read whole at start, to add up from. A grant is
/// written there before it's here or said done (it's money): a call that waits, from async code or a plain thread alike.
pub struct Credits {
    copy: Mutex<Vec<Grant>>,
    owner: Owner,
}

impl Credits {
    /// The ledger from the Bun server at `base`, asked with `key` (waiting up to a minute: both start together).
    pub async fn connect(base: &str, key: &str) -> Result<Credits> {
        let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(15)).build()?;
        let base = base.trim_end_matches('/').to_string();
        let mut last = String::new();
        for _ in 0..120 {
            match http.get(format!("{base}/internal/credits")).header("x-capikoma-internal", key).send().await.and_then(reqwest::Response::error_for_status) {
                Ok(r) => match r.json::<Vec<Grant>>().await {
                    Ok(all) => {
                        tracing::info!("the ledger from the Bun server: {} lines", all.len());
                        let owner = Owner::Bun { http, base, key: key.to_string(), rt: tokio::runtime::Handle::current() };
                        return Ok(Credits { copy: Mutex::new(all), owner });
                    }
                    Err(e) => last = e.to_string(),
                },
                Err(e) => last = e.to_string(),
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
        anyhow::bail!("the Bun server didn't give the ledger: {last}")
    }

    /// The ledger kept in this process only: for the tests.
    #[cfg(test)]
    pub fn here() -> Credits {
        Credits { copy: Mutex::default(), owner: Owner::Here }
    }

    /// `g` written by the Bun server (`once`: only if no grant has its key). -> whether it was made.
    fn write(&self, g: &Grant, once: bool) -> Result<bool> {
        match &self.owner {
            Owner::Bun { http, base, key, rt } => {
                let path = if once { "grant-once" } else { "grant" };
                let ask = async {
                    let r = http.post(format!("{base}/internal/credits/{path}")).header("x-capikoma-internal", key).json(g).send().await?.error_for_status()?;
                    let v: Value = r.json().await?;
                    anyhow::Ok(!once || v["made"] == true)
                };
                // (wait for it: inside the server's runtime without holding its other work, or from a plain thread)
                if tokio::runtime::Handle::try_current().is_ok() { tokio::task::block_in_place(|| rt.block_on(ask)) } else { rt.block_on(ask) }
            }
            // (the caller holds the copy and has looked at its keys already)
            #[cfg(test)]
            Owner::Here => Ok(true),
        }
    }

    /// An operator's adjustment by hand.
    pub fn grant(&self, wallet: &str, usd: f64, note: &str, by: &str) -> Result<Grant> {
        let g = Grant { at: now_ms(), wallet: wallet.to_string(), usd, note: note.to_string(), by: by.to_string(), key: String::new() };
        let mut copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        self.write(&g, false)?;
        copy.push(g.clone());
        Ok(g)
    }

    /// A grant made once by its `key`, however many times it's asked. -> whether it was made now.
    pub fn grant_once(&self, g: Grant) -> Result<bool> {
        let mut copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        if !g.key.is_empty() && copy.iter().any(|x| x.key == g.key) {
            return Ok(false);
        }
        let made = self.write(&g, true)?;
        if made {
            copy.push(g);
        }
        Ok(made)
    }

    pub fn grants(&self) -> Vec<Grant> {
        self.copy.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Added per wallet.
    pub fn added(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        for g in self.grants() {
            *m.entry(g.wallet).or_insert(0.0) += g.usd;
        }
        m
    }
}

/// What a person pays for something that cost us `usd`: the one price of every paid run, the estimate shown before it
/// and the charge said after it.
pub fn price(usd: f64) -> f64 {
    usd * MARGIN
}

/// A wallet's account: added, charged (cost × MARGIN) and what is left.
pub fn summary(added: f64, cost: f64) -> Value {
    let charged = price(cost);
    json!({"added": added, "charged": charged, "left": added - charged, "margin": MARGIN})
}

// ---- top-ups from Capibara (`GET /api/capikoma/recargas?desde=`)

/// One top-up as Capibara lists it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Recarga {
    pub id: i64,
    #[serde(rename = "organizationId")]
    pub organization_id: i64,
    pub usd: f64,
    #[serde(default)]
    pub usuario: Option<Value>,
    #[serde(default)]
    pub creada: String,
}

/// The note every top-up's grant carries.
pub const RECARGA_NOTE: &str = "Recarga desde las ganancias del scan en Capibara Traductor";

/// `recargas`' answer, the ones that can be read (a malformed one is skipped and logged, never taken as money).
pub fn recargas_of(v: &Value) -> Vec<Recarga> {
    v["recargas"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| match serde_json::from_value::<Recarga>(r.clone()) {
            Ok(x) if x.id > 0 && x.organization_id > 0 && x.usd.is_finite() && x.usd > 0.0 => Some(x),
            _ => {
                tracing::error!("capibara: a top-up that can't be read is skipped: id {}", r["id"]);
                None
            }
        })
        .collect()
}

/// Each top-up one grant to its scan's wallet, by its id (the same one twice adds once). -> (how many were added now, the
/// cursor after them: the highest id seen, never lower than `desde`).
pub fn apply_recargas(credits: &Credits, list: &[Recarga], desde: i64) -> (usize, i64) {
    let mut added = 0;
    let mut cursor = desde;
    for r in list {
        let who = r.usuario.as_ref().and_then(|u| u["username"].as_str()).unwrap_or("").to_string();
        let g = Grant { at: now_ms(), wallet: scan_wallet(r.organization_id), usd: r.usd, note: RECARGA_NOTE.into(), by: who, key: format!("recarga:{}", r.id) };
        match credits.grant_once(g) {
            Ok(true) => {
                added += 1;
                tracing::info!("capibara: top-up {} of US$ {:.2} to scan {}", r.id, r.usd, r.organization_id);
            }
            Ok(false) => {}
            // (not written: the cursor stays before it, so it's read again next time)
            Err(e) => {
                tracing::error!("capibara: top-up {}: {e}", r.id);
                return (added, cursor);
            }
        }
        cursor = cursor.max(r.id);
    }
    (added, cursor)
}

/// The last top-up read (`<state>/capibara_recargas.json`).
pub fn read_cursor(state: &Path) -> i64 {
    std::fs::read(state.join("capibara_recargas.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| v["desde"].as_i64()).unwrap_or(0)
}

pub fn write_cursor(state: &Path, desde: i64) -> Result<()> {
    crate::store::write_atomic(&state.join("capibara_recargas.json"), json!({"desde": desde}).to_string().as_bytes())
}

// ---- one-time steps of the switch (remove after 2026-12-01)

/// One-time (remove after 2026-12-01): what `studio` has left goes to Capibara Originals' scan with a note, the two
/// grants under one key so it's never made twice; the members' wallets with anything left are only listed in the log
/// (counts and amounts) and left as they are. `spent`: each wallet's cost to us. -> what moved.
pub fn studio_to_scan(credits: &Credits, spent: &BTreeMap<String, f64>) -> f64 {
    let added = credits.added();
    let left = |w: &str| added.get(w).copied().unwrap_or(0.0) - price(spent.get(w).copied().unwrap_or(0.0));
    let mut moved = 0.0;
    let studio = left("studio");
    if studio > 0.005 && !credits.grants().iter().any(|g| g.key == "switch:studio") {
        let to = scan_wallet(FIRST_SCAN);
        let out = Grant { at: now_ms(), wallet: "studio".into(), usd: -studio, note: format!("Pasado al saldo de Capikoma de {to}"), by: "Capikoma".into(), key: "switch:studio:out".into() };
        let into = Grant { at: now_ms(), wallet: to, usd: studio, note: "Lo que quedaba de los créditos del estudio".into(), by: "Capikoma".into(), key: "switch:studio".into() };
        match credits.grant_once(out).and_then(|_| credits.grant_once(into)) {
            Ok(_) => moved = studio,
            Err(e) => tracing::error!("one-time: studio's credits: {e}"),
        }
    }
    let members: Vec<(String, f64)> = added.keys().chain(spent.keys()).filter(|w| w.starts_with("u:")).collect::<std::collections::BTreeSet<_>>().into_iter().map(|w| (w.clone(), left(w))).filter(|(_, l)| l.abs() > 0.005).collect();
    let amounts: Vec<String> = members.iter().map(|(_, l)| format!("US$ {l:.2}")).collect();
    tracing::info!("one-time: studio's US$ {moved:.2} moved to scan {FIRST_SCAN}; {} member wallet(s) with something left, kept as they are: {}", members.len(), amounts.join(", "));
    moved
}

/// What the switch charges here of the translator's calls before it (remove after 2026-12-01): those Capibara never
/// answered, each by its old key, so a call `cobro` charged there is never charged here too, and one it didn't is charged
/// once. `answered`: the keys of `capibara_charges.jsonl` and `capibara_failed.jsonl`. -> the grants made now.
pub fn settle_unanswered(credits: &Credits, unanswered: &[(String, i64, f64)], answered: &HashSet<String>) -> Vec<Grant> {
    let mut made = vec![];
    for (key, scan, usd) in unanswered {
        if answered.contains(key) || !usd.is_finite() || *usd <= 0.0 || *scan <= 0 {
            continue;
        }
        let g = Grant { at: now_ms(), wallet: scan_wallet(*scan), usd: -price(*usd), note: "Traducir con IA de antes del cambio, que Capibara no llegó a cobrar".into(), by: "Capikoma".into(), key: format!("switch:{key}") };
        match credits.grant_once(g.clone()) {
            Ok(true) => made.push(g),
            Ok(false) => {}
            Err(e) => tracing::error!("one-time: the charge {key}: {e}"),
        }
    }
    made
}

// ---- a scan's billing

/// What a spend line's `what` is called in the billing.
pub fn tool_name(what: &str) -> &'static str {
    match what {
        "chapter_translate" => "Traducir con IA",
        "genfill" => "Relleno generativo",
        "regen" => "Regenerar con IA",
        "agent-chat" => "Agente de la página",
        "capibot" => "Capibot",
        "auto" | "translate" | "translate-read" => "Leer y traducir la página",
        "check" | "mask-review" => "Revisiones",
        "fonts" => "Fuentes",
        "genclean" => "Limpieza con modelo de imágenes",
        "highlights" => "Resaltados",
        _ => "Otras",
    }
}

/// One spend line of a scan, priced.
#[derive(Debug, Clone, PartialEq)]
pub struct Spend {
    pub at: u64,
    pub day: String,
    pub who: String,
    pub work: String,
    pub page: String,
    pub model: String,
    pub what: String,
    /// What it cost us.
    pub cost: f64,
}

/// A day of a scan's spending: its total, by tool, its calls.
type Day<'a> = (f64, BTreeMap<&'static str, f64>, Vec<&'a Spend>);

/// A scan's billing: its balance, its top-ups and adjustments, and its spending by day (newest first), each day by tool
/// and unfolding into its calls. Every amount is what the person pays; the totals add up (`added − charged = left`).
pub fn billing(grants: &[Grant], spends: &[Spend], wallet: &str) -> Value {
    let mine: Vec<&Grant> = grants.iter().filter(|g| g.wallet == wallet).collect();
    let added: f64 = mine.iter().map(|g| g.usd).sum();
    let mut topups: Vec<Value> = mine
        .iter()
        .map(|g| json!({"at": g.at, "by": g.by, "usd": g.usd, "note": g.note, "recarga": g.is_recarga()}))
        .collect();
    topups.reverse();
    let mut days: BTreeMap<String, Day> = BTreeMap::new();
    for s in spends {
        let d = days.entry(s.day.clone()).or_default();
        d.0 += price(s.cost);
        *d.1.entry(tool_name(&s.what)).or_default() += price(s.cost);
        d.2.push(s);
    }
    let charged: f64 = days.values().map(|d| d.0).sum();
    let days: Vec<Value> = days
        .into_iter()
        .rev()
        .map(|(day, (total, tools, mut calls))| {
            calls.sort_by_key(|s| std::cmp::Reverse(s.at));
            let mut tools: Vec<(&str, f64)> = tools.into_iter().collect();
            tools.sort_by(|a, b| b.1.total_cmp(&a.1));
            json!({"day": day, "total": total,
                "tools": tools.iter().map(|(t, u)| json!({"tool": t, "total": u})).collect::<Vec<_>>(),
                "calls": calls.iter().map(|s| json!({"at": s.at, "who": s.who, "work": s.work, "page": s.page, "model": s.model, "tool": tool_name(&s.what), "usd": price(s.cost)})).collect::<Vec<_>>()})
        })
        .collect();
    json!({"wallet": wallet, "added": added, "charged": charged, "left": added - charged, "topups": topups, "days": days})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("credits-{tag}-{}-{}", std::process::id(), now_ms()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn r(id: i64, org: i64, usd: f64) -> Recarga {
        Recarga { id, organization_id: org, usd, usuario: Some(json!({"id": 1, "username": "Ana"})), creada: "2026-11-11T15:00:00.000Z".into() }
    }

    #[test]
    fn a_list_of_top_ups_applied_twice_adds_once() {
        let d = dir("twice");
        let c = Credits::here();
        let list = vec![r(41, 201, 5.0), r(42, 12, 1.0)];
        assert_eq!(apply_recargas(&c, &list, 0), (2, 42));
        assert_eq!(apply_recargas(&c, &list, 0), (0, 42), "the same ones again add nothing");
        // (a restart that lost the cursor reads them from the start: still once)
        assert_eq!(apply_recargas(&c, &list, 40), (0, 42));
        let added = c.added();
        assert_eq!(added["scan:201"], 5.0);
        assert_eq!(added["scan:12"], 1.0);
        let g = c.grants();
        assert_eq!((g[0].by.as_str(), g[0].key.as_str(), g[0].is_recarga()), ("Ana", "recarga:41", true));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn the_cursor_is_kept_on_disk_and_never_goes_back() {
        let d = dir("cursor");
        assert_eq!(read_cursor(&d), 0, "none yet: from the start");
        let c = Credits::here();
        let (_, at) = apply_recargas(&c, &[r(7, 3, 2.0), r(9, 3, 1.0)], read_cursor(&d));
        write_cursor(&d, at).unwrap();
        assert_eq!(read_cursor(&d), 9);
        assert_eq!(apply_recargas(&c, &[], read_cursor(&d)), (0, 9), "nothing new: it stays");
        std::fs::write(d.join("capibara_recargas.json"), "not json").unwrap();
        assert_eq!(read_cursor(&d), 0, "unreadable: from the start, and the keys keep it once");
        assert_eq!(apply_recargas(&c, &[r(7, 3, 2.0), r(9, 3, 1.0)], 0), (0, 9));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn capibaras_answer_is_read_by_its_exact_shape_and_a_bad_one_is_never_money() {
        let v = json!({"status": true, "recargas": [
            {"id": 41, "organizationId": 201, "usd": 5.0, "usuario": {"id": 1, "username": "Ana"}, "creada": "2026-11-11T15:00:00.000Z"},
            {"id": 42, "organizationId": 201, "usd": -3.0, "usuario": null, "creada": ""},
            {"id": 43, "organizationId": 0, "usd": 1.0},
            {"id": "x"},
        ]});
        let l = recargas_of(&v);
        assert_eq!(l.len(), 1);
        assert_eq!((l[0].id, l[0].organization_id, l[0].usd), (41, 201, 5.0));
        assert!(recargas_of(&json!({"status": true})).is_empty());
    }

    #[test]
    fn studio_goes_to_the_first_scan_once_and_the_members_are_left_as_they_are() {
        let d = dir("studio");
        let c = Credits::here();
        c.grant("studio", 10.0, "", "op").unwrap();
        c.grant("u:3", 4.0, "", "op").unwrap();
        let spent: BTreeMap<String, f64> = [("studio".to_string(), 1.5), ("u:3".to_string(), 0.5)].into_iter().collect();
        assert!((studio_to_scan(&c, &spent) - 7.0).abs() < 1e-9, "10 − 1.5 × 2");
        assert_eq!(studio_to_scan(&c, &spent), 0.0, "once");
        let added = c.added();
        assert!((added["scan:201"] - 7.0).abs() < 1e-9);
        assert!((added["studio"] - price(1.5)).abs() < 1e-9, "studio left at zero");
        assert_eq!(added["u:3"], 4.0, "a member's wallet as it was");
        assert!(c.grants().iter().any(|g| g.wallet == "scan:201" && g.note.contains("estudio")));
        // (a studio with nothing left moves nothing)
        let d2 = dir("studio0");
        let c2 = Credits::here();
        c2.grant("studio", 1.0, "", "op").unwrap();
        assert_eq!(studio_to_scan(&c2, &[("studio".to_string(), 0.5)].into_iter().collect()), 0.0);
        assert!(!c2.added().contains_key("scan:201"));
        let _ = std::fs::remove_dir_all(d);
        let _ = std::fs::remove_dir_all(d2);
    }

    #[test]
    fn nothing_is_charged_twice_across_the_switch() {
        let d = dir("switch");
        let c = Credits::here();
        let answered: HashSet<String> = ["trad:a:1:brief".to_string()].into_iter().collect();
        let calls = vec![("trad:a:1:brief".to_string(), 12, 0.05), ("trad:a:1:p.p001".to_string(), 12, 0.1), ("trad:a:1:zero".to_string(), 12, 0.0)];
        let made = settle_unanswered(&c, &calls, &answered);
        assert_eq!(made.len(), 1, "the one Capibara charged isn't charged here, the one it didn't is: {made:?}");
        assert!((c.added()["scan:12"] + 0.2).abs() < 1e-9);
        assert!(settle_unanswered(&c, &calls, &answered).is_empty(), "again: nothing");
        assert!((c.added()["scan:12"] + 0.2).abs() < 1e-9);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn the_billing_adds_up_by_day_and_by_tool() {
        let g = vec![
            Grant { at: 1, wallet: "scan:12".into(), usd: 5.0, note: RECARGA_NOTE.into(), by: "Ana".into(), key: "recarga:1".into() },
            Grant { at: 2, wallet: "scan:12".into(), usd: -1.0, note: "ajuste".into(), by: "op".into(), key: String::new() },
            Grant { at: 3, wallet: "scan:13".into(), usd: 9.0, note: String::new(), by: String::new(), key: String::new() },
        ];
        let s = |at, day: &str, what: &str, cost| Spend { at, day: day.into(), who: "ana".into(), work: "Obra".into(), page: "c01/p001".into(), model: "m".into(), what: what.into(), cost };
        let spends = vec![s(10, "2026-11-09", "chapter_translate", 0.1), s(11, "2026-11-09", "genfill", 0.05), s(20, "2026-11-10", "check", 0.2), s(21, "2026-11-10", "chapter_translate", 0.3)];
        let b = billing(&g, &spends, "scan:12");
        assert_eq!(b["added"], 4.0);
        assert!((b["charged"].as_f64().unwrap() - 1.3).abs() < 1e-9);
        assert!((b["left"].as_f64().unwrap() - 2.7).abs() < 1e-9);
        assert_eq!(b["topups"].as_array().unwrap().len(), 2, "only this scan's");
        assert_eq!(b["topups"][1]["recarga"], true);
        let days = b["days"].as_array().unwrap();
        assert_eq!(days[0]["day"], "2026-11-10", "newest first");
        let total: f64 = days.iter().map(|d| d["total"].as_f64().unwrap()).sum();
        assert!((total - b["charged"].as_f64().unwrap()).abs() < 1e-9, "the days add up to what was charged");
        for d in days {
            let tools: f64 = d["tools"].as_array().unwrap().iter().map(|t| t["total"].as_f64().unwrap()).sum();
            let calls: f64 = d["calls"].as_array().unwrap().iter().map(|t| t["usd"].as_f64().unwrap()).sum();
            assert!((tools - d["total"].as_f64().unwrap()).abs() < 1e-9 && (calls - tools).abs() < 1e-9, "{d}");
        }
        assert_eq!(days[0]["tools"][0]["tool"], "Traducir con IA", "the biggest first");
        assert_eq!(days[1]["calls"][0]["tool"], "Relleno generativo", "the latest call first");
    }

    #[test]
    fn a_wallet_is_its_scan() {
        assert_eq!(scan_wallet(201), "scan:201");
        assert_eq!(scan_of_wallet("scan:201"), Some(201));
        assert_eq!(scan_of_wallet("studio"), None);
        assert_eq!(scan_of_wallet("scan:-3"), None);
        assert_eq!((scan_wallet(-3), scan_of_wallet("group:3")), ("group:3".to_string(), Some(-3)), "a Group's");
    }
}
