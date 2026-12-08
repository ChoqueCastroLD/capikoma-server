import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { app } from "../src/app";
import { db } from "../src/db";
import { migrate } from "../src/schema";
import { importStatesOnce, State } from "../src/state";

const dir = mkdtempSync(join(tmpdir(), "capikoma-st-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

test("the small pieces: brought in once each (an empty one with no file), whole through the internal routes, only known names", async () => {
  const p = db(`file:${join(dir, "t.db")}`);
  await migrate(p, "migrations");
  writeFileSync(join(dir, "gpu-tokens.json"), JSON.stringify({ tokens: [{ id: "a", hash: "h" }] }));
  expect(await importStatesOnce(p, dir)).toEqual(["gpu-tokens", "capibara-emails"]);
  expect(await importStatesOnce(p, dir)).toEqual([]);
  const s = app({ base: "http://127.0.0.1:9" }, {} as never, {} as never, {} as never, {} as never, {} as never, new State(p), "k").listen(0);
  const at = `http://127.0.0.1:${s.server!.port}/internal/state`;
  const h = { "x-capikoma-internal": "k", "content-type": "application/json" };
  expect(await (await fetch(`${at}/gpu-tokens`, { headers: h })).json()).toEqual({ tokens: [{ id: "a", hash: "h" }] });
  expect(await (await fetch(`${at}/capibara-emails`, { headers: h })).json()).toEqual({});
  expect((await fetch(`${at}/capibara-emails`, { method: "PUT", headers: h, body: JSON.stringify(["x"]) })).status).toBe(200);
  expect(await (await fetch(`${at}/capibara-emails`, { headers: h })).json()).toEqual(["x"]);
  expect((await fetch(`${at}/other`, { headers: h })).status).toBe(404);
  s.stop();
  await p.$disconnect();
});
