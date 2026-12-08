//! Two guions that left from the same one, put together by entries: what two people typing in the same guion at once
//! each changed is kept. The server does it when a write arrives that left from a version before another author's
//! (script.rs `write`), and the app when someone's edit arrives while its person is typing (its `Guion::take`): this
//! file is both's (the app includes it from here), so they never disagree.

/// Two guions that left from the same one, put together.
#[derive(Debug, PartialEq)]
pub struct Merged {
    pub text: String,
    /// Nothing of `theirs` was left out: no entry both changed in different ways.
    pub clean: bool,
}

/// `ours` and `theirs`, both written from `base`, as one guion: by entries (the blocks a blank line parts), each side's
/// changes, additions and removals kept. An entry both changed differently stays as `ours` says it (the one writing now is
/// typing there), and what `theirs` added beside it is kept.
pub fn merge3(base: &str, ours: &str, theirs: &str) -> Merged {
    let same = |a: &str, b: &str| a.trim() == b.trim();
    if same(theirs, base) || same(theirs, ours) {
        return Merged { text: ours.to_string(), clean: true };
    }
    if same(ours, base) {
        return Merged { text: theirs.to_string(), clean: true };
    }
    // (an empty guion has no entry)
    fn entries(x: &str) -> Vec<&str> {
        if x.trim().is_empty() { vec![] } else { x.split("\n\n").collect() }
    }
    let (b, o, t) = (entries(base), entries(ours), entries(theirs));
    if b.len().max(o.len()).max(t.len()) > 3000 {
        return Merged { text: ours.to_string(), clean: false };
    }
    // the entries of the base each side kept as they were, in order
    let kept = |x: &[&str]| -> Vec<Option<usize>> {
        let (n, m) = (b.len(), x.len());
        let mut l = vec![vec![0u32; m + 1]; n + 1];
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                l[i][j] = if same(b[i], x[j]) { l[i + 1][j + 1] + 1 } else { l[i + 1][j].max(l[i][j + 1]) };
            }
        }
        let mut at = vec![None; n];
        let (mut i, mut j) = (0, 0);
        while i < n && j < m {
            if same(b[i], x[j]) {
                at[i] = Some(j);
                i += 1;
                j += 1;
            } else if l[i + 1][j] >= l[i][j + 1] {
                i += 1;
            } else {
                j += 1;
            }
        }
        at
    };
    // what each side did to the base, entry by entry: (the base's entry, what it has there instead). An entry changed
    // has its one; an entry gone has none; entries added have no entry of the base (an empty range, where they go).
    type Change = (std::ops::Range<usize>, std::ops::Range<usize>);
    let alike = |a: &str, b: &str| a.split_whitespace().filter(|w| b.split_whitespace().any(|x| x == *w)).count();
    let changes = |at: &[Option<usize>], x: &[&str]| -> Vec<Change> {
        let mut out: Vec<Change> = vec![];
        let (mut pb, mut px) = (0, 0);
        let gap = |bs: std::ops::Range<usize>, xs: std::ops::Range<usize>, out: &mut Vec<Change>| {
            let pair = |k: usize, j: usize| (k..k + 1, j..j + 1);
            if bs.len() == xs.len() {
                out.extend((0..bs.len()).map(|k| pair(bs.start + k, xs.start + k)));
            } else if bs.is_empty() {
                out.push((bs, xs));
            } else if xs.is_empty() {
                out.extend(bs.map(|k| (k..k + 1, xs.start..xs.start)));
            } else if bs.len() == 1 {
                // (one entry where there are several now: the most alike is it, the rest were added around it)
                let it = xs.clone().rev().max_by_key(|j| alike(b[bs.start], x[*j])).unwrap_or(xs.start);
                if it > xs.start {
                    out.push((bs.start..bs.start, xs.start..it));
                }
                out.push(pair(bs.start, it));
                if it + 1 < xs.end {
                    out.push((bs.end..bs.end, it + 1..xs.end));
                }
            } else if xs.len() == 1 {
                // (several entries where there is one now: the most alike stayed, the rest went)
                let it = bs.clone().rev().max_by_key(|k| alike(b[*k], x[xs.start])).unwrap_or(bs.start);
                out.extend(bs.map(|k| if k == it { pair(k, xs.start) } else { (k..k + 1, xs.start..xs.start) }));
            } else {
                // (in order, as far as both go: the rest added after, or gone)
                let n = bs.len().min(xs.len());
                out.extend((0..n).map(|k| pair(bs.start + k, xs.start + k)));
                if xs.len() > n {
                    out.push((bs.end..bs.end, xs.start + n..xs.end));
                } else {
                    out.extend((bs.start + n..bs.end).map(|k| (k..k + 1, xs.end..xs.end)));
                }
            }
        };
        for (i, j) in at.iter().enumerate().filter_map(|(i, j)| j.map(|j| (i, j))) {
            gap(pb..i, px..j, &mut out);
            (pb, px) = (i + 1, j + 1);
        }
        gap(pb..at.len(), px..x.len(), &mut out);
        out
    };
    let (co, ct) = (changes(&kept(&o), &o), changes(&kept(&t), &t));
    let on = |l: &[Change], p: usize| l.iter().find(|(r, _)| r.contains(&p)).map(|(_, x)| x.clone());
    let mut out: Vec<&str> = vec![];
    let mut clean = true;
    for p in 0..=b.len() {
        // what each added before this entry: ours, then theirs (the same entry typed by both, once)
        let added: Vec<&str> = co.iter().filter(|(r, _)| r.is_empty() && r.start == p).flat_map(|(_, x)| o[x.clone()].iter().copied()).collect();
        out.extend_from_slice(&added);
        for (_, x) in ct.iter().filter(|(r, _)| r.is_empty() && r.start == p) {
            out.extend(t[x.clone()].iter().copied().filter(|n| !added.iter().any(|h| same(h, n))));
        }
        if p == b.len() {
            break;
        }
        match (on(&co, p), on(&ct, p)) {
            (None, None) => out.push(b[p]),
            (Some(mine), None) => out.extend_from_slice(&o[mine]),
            (None, Some(their)) => out.extend_from_slice(&t[their]),
            // (the same entry by both: ours stays, as it is typed or gone; clean only when theirs did the same)
            (Some(mine), Some(their)) => {
                let (mine, their) = (&o[mine], &t[their]);
                clean &= mine.len() == their.len() && mine.iter().zip(their.iter()).all(|(a, b)| same(a, b));
                out.extend_from_slice(mine);
            }
        }
    }
    Merged { text: out.join("\n\n"), clean }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_guions_from_one_are_put_together_by_entries() {
        let m = |b: &str, o: &str, t: &str| merge3(b, o, t);
        let base = "uno\n\ndos\n\ntres";
        // each changed another entry: both changes
        assert_eq!(m(base, "uno!\n\ndos\n\ntres", "uno\n\ndos\n\ntres?"), Merged { text: "uno!\n\ndos\n\ntres?".into(), clean: true });
        // one added at the start, the other at the end; one took an entry out while the other changed another
        assert_eq!(m(base, "cero\n\nuno\n\ndos\n\ntres", "uno\n\ndos\n\ntres\n\ncuatro"), Merged { text: "cero\n\nuno\n\ndos\n\ntres\n\ncuatro".into(), clean: true });
        assert_eq!(m(base, "uno\n\ntres", "uno\n\ndos\n\ntres!"), Merged { text: "uno\n\ntres!".into(), clean: true });
        // only one of them changed anything, or both the same: that one
        assert_eq!(m(base, base, "uno\n\ndos"), Merged { text: "uno\n\ndos".into(), clean: true });
        assert_eq!(m(base, "uno\n\ndos", base), Merged { text: "uno\n\ndos".into(), clean: true });
        assert_eq!(m(base, "uno!\n\ndos\n\ntres", "uno!\n\ndos\n\ntres"), Merged { text: "uno!\n\ndos\n\ntres".into(), clean: true });
        // the same entry by both: ours stays, said as not clean; theirs elsewhere still comes in
        assert_eq!(m(base, "uno\n\ndos de A\n\ntres", "uno!\n\ndos de B\n\ntres"), Merged { text: "uno!\n\ndos de A\n\ntres".into(), clean: false });
        // ours joined two entries where theirs added one between them: ours, and what theirs added
        assert_eq!(m(base, "uno\n\ndos y tres juntos", "uno\n\ndos\n\nnueva de B\n\ntres"), Merged { text: "uno\n\ndos y tres juntos\n\nnueva de B".into(), clean: true });
        // an entry changed by ours where theirs changed it and added one after: ours there, their new one after it
        assert_eq!(m("ya no\n\nhola", "ya no\n\nhola, tú", "ya no\n\nadiós\n\nnueva"), Merged { text: "ya no\n\nhola, tú\n\nnueva".into(), clean: false });
        assert_eq!(m("ya no\n\nhola amigo", "ya no\n\nhola amigo mío", "ya no\n\nantes\n\nhola amigo\n\ndespués"), Merged { text: "ya no\n\nantes\n\nhola amigo mío\n\ndespués".into(), clean: true });
        // neighbouring entries, each by one of them; the same new entry typed by both, once
        assert_eq!(m(base, "uno\n\ndos de A\n\ntres", "uno\n\ndos\n\ntres de B"), Merged { text: "uno\n\ndos de A\n\ntres de B".into(), clean: true });
        assert_eq!(m(base, "uno\n\ndos\n\ntres\n\nfin", "uno\n\ndos\n\ntres\n\nfin"), Merged { text: "uno\n\ndos\n\ntres\n\nfin".into(), clean: true });
        assert_eq!(m(base, "uno\n\ndos\n\ntres\n\nfin", "uno!\n\ndos\n\ntres\n\nfin"), Merged { text: "uno!\n\ndos\n\ntres\n\nfin".into(), clean: true });
        // a line break inside an entry is the entry's own
        assert_eq!(m("uno\ndos\n\ntres", "uno\ndos!\n\ntres", "uno\ndos\n\ntres?"), Merged { text: "uno\ndos!\n\ntres?".into(), clean: true });
        // everything cut by one while the other typed in an entry: cut, as the one writing now says, and not clean
        assert!(!m(base, "", "uno\n\ndos!\n\ntres").clean);
        // typed in an entry by one while the other cut everything: the typed entry stays
        assert_eq!(m(base, "uno\n\ndos!\n\ntres", ""), Merged { text: "dos!".into(), clean: false });
    }
}
