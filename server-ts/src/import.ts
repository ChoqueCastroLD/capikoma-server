/**
 * The one-time import (checklist-velocidad §4, step 4): the Rust server's JSON (`accounts.json`, `groups.json`,
 * `credits.jsonl`, `agent-tokens.json` in its state folder) into the database, row to row, the same ids. A dry run by
 * default: it reads and counts. `--apply` writes (upserts: running it again changes nothing) and checks the counts back.
 * The JSON files are only read: they stay as they are, a backup.
 *
 *   bun src/import.ts <state dir> [--apply]
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { db } from "./db";
import type { PrismaClient } from "./generated/prisma/client";

type Json = Record<string, unknown>;
const big = (v: unknown) => BigInt(Math.trunc(Number(v ?? 0)));
const read = (p: string): Json | Json[] | null => (existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : null);

export type Read = {
  users: Json[];
  sessions: Json[];
  groups: Json[];
  invites: Json[];
  grants: Json[];
  tokens: Json[];
};

const userData = (u: Json) => ({ capibaraId: Number(u.capibara_id ?? 0), username: String(u.username ?? ""), slug: (u.slug as string) ?? null, imageUrl: (u.image_url as string) ?? null, photo: u.photo == null ? null : big(u.photo), email: (u.email as string) ?? null, created: big(u.created), lastSeen: big(u.last_seen) });

/** What the state folder holds. */
export function readState(dir: string): Read {
  const acc = (read(join(dir, "accounts.json")) ?? {}) as Json;
  const grp = (read(join(dir, "groups.json")) ?? {}) as Json;
  const credits = existsSync(join(dir, "credits.jsonl"))
    ? readFileSync(join(dir, "credits.jsonl"), "utf8").split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l) as Json)
    : [];
  return {
    users: (acc.users as Json[]) ?? [],
    sessions: (acc.sessions as Json[]) ?? [],
    groups: (grp.groups as Json[]) ?? [],
    invites: (grp.invites as Json[]) ?? [],
    grants: credits,
    tokens: ((read(join(dir, "agent-tokens.json")) as Json[]) ?? []),
  };
}

export function counts(r: Read) {
  return { users: r.users.length, sessions: r.sessions.length, groups: r.groups.length, members: r.groups.reduce((n, g) => n + ((g.members as Json[]) ?? []).length, 0), invites: r.invites.length, grants: r.grants.length, tokens: r.tokens.length };
}

/** Writes what `readState` read; -> the database's counts after. */
export async function apply(r: Read, url?: string) {
  const p = db(url);
  for (const u of r.users) {
    const data = userData(u);
    await p.user.upsert({ where: { id: Number(u.id) }, create: { id: Number(u.id), ...data }, update: data });
  }
  const users = new Set(r.users.map((u) => Number(u.id)));
  for (const s of r.sessions.filter((s) => users.has(Number(s.user)))) {
    await p.session.upsert({ where: { hash: String(s.hash) }, create: { hash: String(s.hash), userId: Number(s.user), exp: big(s.exp) }, update: { exp: big(s.exp) } });
  }
  for (const g of r.groups) {
    const data = { name: String(g.name), ownerId: Number(g.owner), created: big(g.created) };
    await p.group.upsert({ where: { id: Number(g.id) }, create: { id: Number(g.id), ...data }, update: data });
    for (const m of (g.members as Json[]) ?? []) {
      const perm = { usar: !!m.usar, gastar: !!m.gastar, invitar: !!m.invitar };
      await p.member.upsert({ where: { groupId_userId: { groupId: Number(g.id), userId: Number(m.user) } }, create: { groupId: Number(g.id), userId: Number(m.user), ...perm }, update: perm });
    }
  }
  for (const i of r.invites) {
    const data = { groupId: Number(i.group), by: Number(i.by), token: String(i.token), email: (i.email as string) ?? null, exp: big(i.exp) };
    await p.invite.upsert({ where: { id: Number(i.id) }, create: { id: Number(i.id), ...data }, update: data });
  }
  // (the ledger has no ids: its lines in order, written once; a second run finds them and adds nothing)
  if ((await p.grant.count()) === 0) {
    for (const g of r.grants) {
      await p.grant.create({ data: { at: big(g.at), wallet: String(g.wallet), usd: Number(g.usd), note: String(g.note ?? ""), by: String(g.by ?? ""), key: String(g.key ?? "") } });
    }
  }
  for (const t of r.tokens) {
    const user = t.user == null || !users.has(Number(t.user)) ? null : Number(t.user);
    const data = { name: String(t.name), hash: String(t.hash), projects: JSON.stringify(t.projects ?? []), newWorks: !!t.new_works, perms: JSON.stringify(t.perms ?? []), by: String(t.by ?? ""), userId: user, created: big(t.created), used: big(t.used), calls: Number(t.calls ?? 0), expires: big(t.expires), revoked: big(t.revoked) };
    await p.agentToken.upsert({ where: { id: String(t.id) }, create: { id: String(t.id), ...data }, update: data });
  }
  const after = { users: await p.user.count(), sessions: await p.session.count(), groups: await p.group.count(), members: await p.member.count(), invites: await p.invite.count(), grants: await p.grant.count(), tokens: await p.agentToken.count() };
  await p.$disconnect();
  return after;
}

/**
 * The accounts and sessions of `<state>/accounts.json` into a database with no account yet (the first start of the Bun
 * server that owns them); after that the database is what holds them. -> what came in, or null (nothing to do).
 */
export async function importAccountsOnce(p: PrismaClient, dir: string): Promise<{ users: number; sessions: number } | null> {
  if ((await p.user.count()) > 0) return null;
  const r = readState(dir);
  if (!r.users.length) return null;
  const users = new Set(r.users.map((u) => Number(u.id)));
  const sessions = r.sessions.filter((s) => users.has(Number(s.user)));
  await p.$transaction([
    ...r.users.map((u) => p.user.create({ data: { id: Number(u.id), ...userData(u) } })),
    ...sessions.map((s) => p.session.create({ data: { hash: String(s.hash), userId: Number(s.user), exp: big(s.exp) } })),
  ]);
  return { users: r.users.length, sessions: sessions.length };
}

if (import.meta.main) {
  const [dir, flag] = process.argv.slice(2);
  if (!dir) {
    console.error("bun src/import.ts <state dir> [--apply]");
    process.exit(2);
  }
  const r = readState(dir);
  const want = counts(r);
  console.log("en los JSON:", want);
  if (flag !== "--apply") {
    console.log("prueba en seco: nada escrito (--apply para escribir)");
  } else {
    const got = await apply(r);
    const live = { ...want, sessions: r.sessions.filter((s) => r.users.some((u) => Number(u.id) === Number(s.user))).length };
    console.log("en la base:", got);
    const off = Object.entries(live).filter(([k, v]) => (got as Record<string, number>)[k] !== v);
    if (off.length) {
      console.error("no coinciden:", off);
      process.exit(1);
    }
    console.log("todo coincide");
  }
}
