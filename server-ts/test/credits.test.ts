import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { app } from "../src/app";
import { Credits, type GrantJson, importCreditsOnce } from "../src/credits";
import { db } from "../src/db";
import { migrate } from "../src/schema";

const dir = mkdtempSync(join(tmpdir(), "capikoma-cr-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

test("the ledger: in order, a keyed grant once, credits.jsonl brought in once, through the internal routes", async () => {
  const p = db(`file:${join(dir, "t.db")}`);
  await migrate(p, "migrations");
  writeFileSync(join(dir, "credits.jsonl"), `${JSON.stringify({ at: 1, wallet: "scan:201", usd: 5, note: "a", by: "op" })}\nnot json\n${JSON.stringify({ at: 2, wallet: "scan:201", usd: 2.5, note: "", by: "", key: "recarga:9" })}\n`);
  expect(await importCreditsOnce(p, dir)).toBe(2);
  expect(await importCreditsOnce(p, dir)).toBeNull();
  const c = new Credits(p);
  expect(await c.grantOnce({ at: 3, wallet: "scan:201", usd: 2.5, note: "", by: "", key: "recarga:9" })).toBe(false);
  expect(await c.grantOnce({ at: 4, wallet: "group:3", usd: 1, note: "", by: "", key: "recarga:10" })).toBe(true);
  const s = app({ base: "http://127.0.0.1:9" }, {} as never, {} as never, c, {} as never, {} as never, {} as never, "k").listen(0);
  const at = `http://127.0.0.1:${s.server!.port}/internal/credits`;
  const h = { "x-capikoma-internal": "k", "content-type": "application/json" };
  const made = (await (await fetch(`${at}/grant`, { method: "POST", headers: h, body: JSON.stringify({ at: 5, wallet: "scan:201", usd: -0.5, note: "ajuste", by: "luis" }) })).json()) as GrantJson;
  expect(made).toEqual({ at: 5, wallet: "scan:201", usd: -0.5, note: "ajuste", by: "luis" });
  expect(await (await fetch(`${at}/grant-once`, { method: "POST", headers: h, body: JSON.stringify({ at: 6, wallet: "scan:201", usd: 1, note: "", by: "", key: "recarga:10" }) })).json()).toEqual({ made: false });
  const all = (await (await fetch(at, { headers: h })).json()) as GrantJson[];
  expect(all.map((g) => [g.at, g.usd, g.key ?? ""])).toEqual([[1, 5, ""], [2, 2.5, "recarga:9"], [4, 1, "recarga:10"], [5, -0.5, ""]]);
  s.stop();
  await p.$disconnect();
});
