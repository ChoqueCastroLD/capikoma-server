import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { apply, counts, readState } from "../src/import";

const dir = mkdtempSync(join(tmpdir(), "capikoma-import-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

test("the Rust server's JSON into the database, the same rows twice over", async () => {
  writeFileSync(join(dir, "accounts.json"), JSON.stringify({ users: [{ id: 7, capibara_id: 123, username: "ana", created: 1, last_seen: 5 }, { id: 8, capibara_id: 0, username: "bea", email: "bea@correo.test", created: 2 }], sessions: [{ hash: "h1", user: 7, exp: 99 }, { hash: "gone", user: 42, exp: 1 }], next_id: 9 }));
  writeFileSync(join(dir, "groups.json"), JSON.stringify({ groups: [{ id: 3, name: "Mi grupo", owner: 8, created: 3, members: [{ user: 8, usar: true, gastar: true, invitar: true }, { user: 7, usar: true }] }], invites: [{ id: 1, group: 3, by: 8, token: "AAAA-BBBB-CCCC-DDDD", exp: 10 }] }));
  writeFileSync(join(dir, "credits.jsonl"), [{ at: 1, wallet: "scan:201", usd: 5, key: "recarga:9" }, { at: 2, wallet: "scan:201", usd: -0.25, note: "IA" }].map((g) => JSON.stringify(g)).join("\n") + "\n");
  writeFileSync(join(dir, "agent-tokens.json"), JSON.stringify([{ id: "t1", name: "Mi PC", hash: "x".repeat(64), projects: ["*"], perms: ["read"], by: "ana", user: 7, created: 4 }]));
  const r = readState(dir);
  expect(counts(r)).toEqual({ users: 2, sessions: 2, groups: 1, members: 2, invites: 1, grants: 2, tokens: 1 });
  const url = `file:${join(dir, "t.db")}`;
  const push = Bun.spawnSync(["bunx", "prisma", "db", "push"], { env: { ...process.env, CAPIKOMA_TS_DB: url }, stdout: "pipe", stderr: "pipe" });
  expect(push.exitCode).toBe(0);
  const want = { users: 2, sessions: 1, groups: 1, members: 2, invites: 1, grants: 2, tokens: 1 };
  expect(await apply(r, url)).toEqual(want);
  // (again: upserts, the ledger once)
  expect(await apply(r, url)).toEqual(want);
});
