import { afterAll, beforeAll, expect, test } from "bun:test";
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Accounts, sha256Hex } from "../src/accounts";
import { app } from "../src/app";
import { db } from "../src/db";
import { importAccountsOnce } from "../src/import";

// The same cases as accounts.rs's tests, on a database of its own.
const dir = mkdtempSync(join(tmpdir(), "capikoma-acc-"));
const url = `file:${join(dir, "t.db")}`;
const p = db(url);
let now = 1_000_000;
const a = new Accounts(p, () => now);

beforeAll(() => {
  const push = Bun.spawnSync(["bunx", "prisma", "db", "push"], { env: { ...process.env, CAPIKOMA_TS_DB: url }, stdout: "pipe", stderr: "pipe" });
  expect(push.exitCode).toBe(0);
});
afterAll(async () => {
  await p.$disconnect();
  rmSync(dir, { recursive: true, force: true });
});

test("the row is found by capibara_id and made the first time", async () => {
  const { user: u, token: s1 } = await a.signIn(123, "ana", "https://x/a.webp");
  expect([u.capibara_id, u.username, u.image_url]).toEqual([123, "ana", "https://x/a.webp"]);
  await a.setName(u.id, "Ana");
  const { user: again, token: s2 } = await a.signIn(123, "otro", "https://x/b.webp");
  expect([again.id, again.username]).toEqual([u.id, "Ana"]);
  expect(s1).not.toBe(s2);
  expect((await a.byToken(s1))?.id).toBe(u.id);
  expect((await a.byToken(s2))?.id).toBe(u.id);
  const { user: other, token: s3 } = await a.signIn(9, "ana", "");
  expect(other.id).not.toBe(u.id);
  expect(other.image_url).toBeNull();
  expect(await a.signOutAll(u.id)).toBe(2);
  expect(await a.byToken(s1)).toBeNull();
  expect((await a.byToken(s3))?.username).toBe("ana");
  await expect(a.signIn(0, "x", "")).rejects.toThrow("no account");
  // (a session ends with its 30 days)
  now += 31 * 86_400_000;
  expect(await a.byToken(s3)).toBeNull();
});

test("email accounts, names and photos", async () => {
  const { user: e, token } = await a.signInEmail("bea@correo.test");
  expect([e.capibara_id, e.username, e.email]).toEqual([0, "bea", "bea@correo.test"]);
  expect((await a.signInEmail("bea@correo.test")).user.id).toBe(e.id);
  await expect(a.setName(e.id, "  ")).rejects.toThrow("vacío");
  expect((await a.setPhoto(e.id, 55)).photo).toBe(55);
  const gone = await a.setPhoto(e.id, null);
  expect([gone.photo, gone.image_url]).toEqual([undefined, null]);
  await a.signOut(token);
  expect(await a.byToken(token)).toBeNull();
  const all = await a.all();
  expect(all.users.length).toBe(3);
  expect(all.sessions.every((s) => s.hash.length === 64)).toBe(true);
});

test("the Rust server's questions: only with the key, from this machine", async () => {
  const s = app({ base: "http://127.0.0.1:9" }, a, {} as never, {} as never, {} as never, {} as never, {} as never, "k1").listen(0);
  const at = `http://127.0.0.1:${s.server!.port}/internal/accounts`;
  expect((await fetch(at)).status).toBe(403);
  expect((await fetch(at, { headers: { "x-capikoma-internal": "nope" } })).status).toBe(403);
  const h = { "x-capikoma-internal": "k1", "content-type": "application/json" };
  const r = await fetch(`${at}/sign-in`, { method: "POST", headers: h, body: JSON.stringify({ capibara_id: 77, username: "carl", avatar: "" }) });
  const j = (await r.json()) as { user: { id: number }; token: string };
  const all = (await (await fetch(at, { headers: h })).json()) as { sessions: { hash: string }[] };
  expect(all.sessions.some((x) => x.hash === sha256Hex(j.token))).toBe(true);
  const bad = await fetch(`${at}/photo`, { method: "POST", headers: h, body: JSON.stringify({ id: 999, version: 1 }) });
  expect([bad.status, ((await bad.json()) as { error: string }).error]).toEqual([400, "no such account"]);
  s.stop();
});

test("accounts.json comes in once, to an empty database", async () => {
  const d2 = mkdtempSync(join(tmpdir(), "capikoma-imp-"));
  const u2 = `file:${join(d2, "t.db")}`;
  expect(Bun.spawnSync(["bunx", "prisma", "db", "push"], { env: { ...process.env, CAPIKOMA_TS_DB: u2 }, stdout: "pipe", stderr: "pipe" }).exitCode).toBe(0);
  writeFileSync(join(d2, "accounts.json"), JSON.stringify({ users: [{ id: 11, capibara_id: 1, username: "luis", created: 2, last_seen: 5 }], sessions: [{ hash: "h11", user: 11, exp: 9_999_999_999_999 }, { hash: "x", user: 4, exp: 1 }] }));
  const q = db(u2);
  expect(await importAccountsOnce(q, d2)).toEqual({ users: 1, sessions: 1 });
  expect(await importAccountsOnce(q, d2)).toBeNull();
  expect((await new Accounts(q).all()).users.map((u) => u.username)).toEqual(["luis"]);
  await q.$disconnect();
  rmSync(d2, { recursive: true, force: true });
});

test("the migrations make exactly the schema, each once; an older database counts as at 0001", async () => {
  const d3 = mkdtempSync(join(tmpdir(), "capikoma-mig-"));
  const u3 = `file:${join(d3, "t.db")}`;
  const q = db(u3);
  const { migrate } = await import("../src/schema");
  const all = await migrate(q, "migrations");
  expect(all[0]).toBe("0001_cuentas.sql");
  expect(await migrate(q, "migrations")).toEqual([]);
  const diff = Bun.spawnSync(["bunx", "prisma", "migrate", "diff", "--from-config-datasource", "--to-schema", "prisma/schema.prisma", "--exit-code"], { env: { ...process.env, CAPIKOMA_TS_DB: u3 }, stdout: "pipe", stderr: "pipe" });
  // (only the files' own record differs from the schema)
  const extra = diff.stdout.toString().split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("[-] Removed tables"));
  expect(extra).toEqual(["- _migraciones"]);
  expect((await new Accounts(q).signInEmail("x@y.z")).user.username).toBe("x");
  await q.$disconnect();
  // (a database made before the files, as production's first one: 0001's tables, no record; 0001 taken as there)
  const u4 = `file:${join(d3, "old.db")}`;
  const only1 = join(d3, "m1");
  mkdirSync(only1);
  copyFileSync("migrations/0001_cuentas.sql", join(only1, "0001_cuentas.sql"));
  const o = db(u4);
  await migrate(o, only1);
  await o.$executeRawUnsafe('DROP TABLE "_migraciones"');
  expect(await migrate(o, "migrations")).toEqual(all.slice(1));
  await o.$disconnect();
  rmSync(d3, { recursive: true, force: true });
});
