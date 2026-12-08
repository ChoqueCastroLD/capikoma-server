//! Groups: for people with no scan on Capibara Traductor, Capikoma's own team. A Group is to Capikoma what a scan is:
//! its works, its balance (a wallet operators top up by hand), Capibot and its memory, its fonts, a PC's «Mi scan o
//! grupo». Made with just a name by a signed-in person, who is its owner (at most 3 each).
//!
//! A Group is a scan with a negative id everywhere a scan's id goes (Capibara's ids are positive, so they never meet):
//! group 3 is scan -3, its wallet `group:3` (credits.rs), its works' `scan.json` say `{"group": 3}` (capibara.rs). Who
//! may do what in one is here, read with Capibara's scans in one place (capibara.rs `known`).
//!
//! The Groups and their rules are the Bun server's (server-ts/src/groups.ts, grouprules.ts; its routes answer them).
//! This keeps a copy to read what each person may do (capibara.rs `known`): read at start, read again when the Bun server
//! says it changed them. Nothing is written here.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// One person in a Group and what they may do there (the owner may do all of it).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Member {
    pub user: u64,
    #[serde(default)]
    pub usar: bool,
    #[serde(default)]
    pub gastar: bool,
    #[serde(default)]
    pub invitar: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Group {
    pub id: u64,
    pub name: String,
    pub owner: u64,
    pub created: u64,
    #[serde(default)]
    pub members: Vec<Member>,
}

/// The Groups' state as the Bun server keeps it (its invitations are its own: not read here).
#[derive(Clone, Default, Serialize, Deserialize)]
struct File {
    #[serde(default)]
    groups: Vec<Group>,
    /// The scan or Group each Capikoma account (no Capibara link) is on.
    #[serde(default)]
    here: BTreeMap<u64, i64>,
    /// The accounts made with a Capikoma code: they stand by their Groups alone.
    #[serde(default)]
    own: BTreeSet<u64>,
}

pub struct Groups {
    file: Mutex<File>,
    bun: Option<crate::bunstate::Bun>,
}

/// Group `g` as a scan's id.
pub fn scan_id(g: u64) -> i64 {
    -(g as i64)
}

/// The Group behind a scan's id, if it is one.
pub fn group_of(scan: i64) -> Option<u64> {
    (scan < 0).then(|| scan.unsigned_abs())
}

impl Groups {
    /// The copy from the Bun server (waiting up to a minute: both start together).
    pub async fn connect(bun: crate::bunstate::Bun) -> anyhow::Result<Groups> {
        let file: File = bun.load("groups").await?;
        tracing::info!("groups from the Bun server: {}", file.groups.len());
        Ok(Groups { file: Mutex::new(file), bun: Some(bun) })
    }

    /// The copy read again: the Bun server changed the Groups.
    pub async fn reload(&self) -> anyhow::Result<()> {
        if let Some(b) = &self.bun {
            let file: File = b.load("groups").await?;
            *self.file.lock().unwrap_or_else(|e| e.into_inner()) = file;
        }
        Ok(())
    }

    /// Groups given whole, in this process: for the tests.
    #[cfg(test)]
    pub fn here_only() -> Groups {
        Groups { file: Mutex::default(), bun: None }
    }

    /// For the tests: the state as the Bun server would have it after its rules ran.
    #[cfg(test)]
    pub fn set_for_test(&self, groups: Vec<Group>, here: &[(u64, i64)], own: &[u64]) {
        *self.file.lock().unwrap() = File { groups, here: here.iter().copied().collect(), own: own.iter().copied().collect() };
    }

    fn with<T>(&self, f: impl FnOnce(&File) -> T) -> T {
        f(&self.file.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn is_own(&self, user: u64) -> bool {
        self.with(|f| f.own.contains(&user))
    }

    /// A person's Groups as scans (`grupo` set), in the order they joined them.
    pub(crate) fn scans_of(&self, user: u64) -> Vec<crate::capibara::Scan> {
        self.with(|f| {
            f.groups
                .iter()
                .filter_map(|g| {
                    let m = g.members.iter().find(|m| m.user == user)?;
                    Some(crate::capibara::Scan {
                        id: scan_id(g.id),
                        nombre: g.name.clone(),
                        slug: String::new(),
                        logo: None,
                        habilitado: true,
                        puede_usar: m.usar,
                        puede_gastar: m.gastar,
                        // (a Group isn't on Capibara: nothing of it goes up there)
                        puede_publicar: false,
                        grupo: true,
                        dueno: g.owner == user,
                    })
                })
                .collect()
        })
    }

    pub fn get(&self, id: u64) -> Option<Group> {
        self.with(|f| f.groups.iter().find(|g| g.id == id).cloned())
    }

    /// Where a Capikoma account is.
    pub fn here(&self, user: u64) -> Option<i64> {
        self.with(|f| f.here.get(&user).copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_group_is_a_negative_scan_and_its_members_scans_say_what_each_may_do() {
        let g = Groups::here_only();
        g.set_for_test(vec![Group { id: 1, name: "Los del sótano".into(), owner: 7, created: 1, members: vec![Member { user: 7, usar: true, gastar: true, invitar: true }, Member { user: 8, usar: true, gastar: false, invitar: false }] }], &[(7, -1)], &[8]);
        assert_eq!((scan_id(1), group_of(-1), group_of(12)), (-1, Some(1), None));
        let s = g.scans_of(7);
        assert!(s[0].grupo && s[0].dueno && s[0].puede_usar && s[0].puede_gastar && s[0].id == -1);
        let b = g.scans_of(8);
        assert!(!b[0].dueno && b[0].puede_usar && !b[0].puede_gastar);
        assert!(g.scans_of(9).is_empty());
        assert_eq!((g.here(7), g.here(8), g.is_own(8), g.is_own(7)), (Some(-1), None, true, false));
    }
}
