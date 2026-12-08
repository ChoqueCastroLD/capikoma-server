import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { app } from "../src/app";
import { db } from "../src/db";
import { importLinksOnce, Links, type LinksJson } from "../src/links";
import { migrate } from "../src/schema";

const dir = mkdtempSync(join(tmpdir(), "capikoma-lnk-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

test("the Capibara sessions: brought in once, whole state in and out through the internal routes", async () => {
  const p = db(`file:${join(dir, "t.db")}`);
  await migrate(p, "migrations");
  const first: LinksJson = { "11": { sesion: "s1", capibara_id: 1, username: "luis", avatar: "https://x/a.webp", scan: 201, team: { at: 5, scans: [{ id: 201, nombre: "Capibara Originals" }] } } };
  writeFileSync(join(dir, "capibara_links.json"), JSON.stringify(first));
  expect(await importLinksOnce(p, dir)).toBe(1);
  expect(await importLinksOnce(p, dir)).toBeNull();
  const s = app({ base: "http://127.0.0.1:9" }, {} as never, {} as never, {} as never, new Links(p), {} as never, {} as never, "k").listen(0);
  const at = `http://127.0.0.1:${s.server!.port}/internal/links`;
  const h = { "x-capikoma-internal": "k", "content-type": "application/json" };
  expect(await (await fetch(at, { headers: h })).json()).toEqual(first);
  const next: LinksJson = { "12": { sesion: "s2", capibara_id: 2, username: "ana", avatar: "", scan: null, team: null } };
  expect((await fetch(at, { method: "PUT", headers: h, body: JSON.stringify(next) })).status).toBe(200);
  expect(await (await fetch(at, { headers: h })).json()).toEqual(next);
  expect((await fetch(at)).status).toBe(403);
  s.stop();
  await p.$disconnect();
});
