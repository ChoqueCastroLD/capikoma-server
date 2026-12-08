import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { app } from "../src/app";
import { db } from "../src/db";
import { migrate } from "../src/schema";
import { importTokensOnce, Tokens } from "../src/tokens";

const dir = mkdtempSync(join(tmpdir(), "capikoma-tok-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

test("the agents' tokens: whole, every field kept, brought in once, through the internal routes", async () => {
  const p = db(`file:${join(dir, "t.db")}`);
  await migrate(p, "migrations");
  await p.user.create({ data: { id: 11, capibaraId: 1, username: "luis", created: 1n } });
  const t1 = { id: "ab12cd34", name: "agente", hash: "h1", projects: ["*"], new_works: true, perms: ["read", "letter"], wallet: "u:11", by: "luis", user: 11, created: 5, used: 6, calls: 7, expires: 0, revoked: 0, capibot: true, chapter: { max: 40 } };
  const t2 = { ...t1, id: "ef56", hash: "h2", user: 99, wallet: "u:99" };
  writeFileSync(join(dir, "agent-tokens.json"), JSON.stringify([t1, t2]));
  expect(await importTokensOnce(p, dir)).toBe(2);
  expect(await importTokensOnce(p, dir)).toBeNull();
  const s = app({ base: "http://127.0.0.1:9" }, {} as never, {} as never, {} as never, {} as never, new Tokens(p), {} as never, "k").listen(0);
  const at = `http://127.0.0.1:${s.server!.port}/internal/tokens`;
  const h = { "x-capikoma-internal": "k", "content-type": "application/json" };
  expect(await (await fetch(at, { headers: h })).json()).toEqual([t1, t2]);
  expect((await p.agentToken.findUniqueOrThrow({ where: { id: "ef56" } })).userId).toBeNull();
  const revoked = { ...t1, revoked: 9 };
  expect((await fetch(at, { method: "PUT", headers: h, body: JSON.stringify([revoked]) })).status).toBe(200);
  expect(await (await fetch(at, { headers: h })).json()).toEqual([revoked]);
  s.stop();
  await p.$disconnect();
});
