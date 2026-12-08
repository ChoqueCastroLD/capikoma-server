import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Accounts } from "../src/accounts";
import { app } from "../src/app";
import { db } from "../src/db";
import { migrate } from "../src/schema";

// Rust stand-in: it records what it was told changed, and answers anything else saying it's Rust.
const dir = mkdtempSync(join(tmpdir(), "capikoma-rt-"));
const p = db(`file:${join(dir, "t.db")}`);
const accounts = new Accounts(p);
const told: string[] = [];
let rust: ReturnType<typeof Bun.serve>;
let front: ReturnType<ReturnType<typeof app>["listen"]>;
let at = "";

beforeAll(async () => {
  await migrate(p, "migrations");
  rust = Bun.serve({
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      if (url.pathname === "/capikoma/internal/changed" && req.headers.get("x-capikoma-internal") === "k") {
        told.push(((await req.json()) as { what: string }).what);
        return Response.json({ ok: true });
      }
      return Response.json({ rust: url.pathname });
    },
  });
  front = app({ base: `http://127.0.0.1:${rust.port}` }, accounts, {} as never, {} as never, {} as never, {} as never, {} as never, "k").listen(0);
  at = `http://127.0.0.1:${front.server!.port}/capikoma`;
});
afterAll(async () => {
  front.stop();
  rust.stop();
  await p.$disconnect();
  rmSync(dir, { recursive: true, force: true });
});

test("the name: changed by its person, Rust told; without a session, refused; an empty name, said", async () => {
  const { user, token } = await accounts.signIn(5, "ana", "https://x/a.webp");
  const c = { cookie: `vs_session=${token}`, "content-type": "application/json" };
  const r = await fetch(`${at}/api/me`, { method: "POST", headers: c, body: JSON.stringify({ username: "  Ana  " }) });
  expect(await r.json()).toEqual({ id: user.id, username: "Ana", slug: null, imageUrl: `api/avatar/${user.id}`, created: user.created, lastSeen: user.last_seen });
  expect(told).toEqual(["accounts"]);
  expect((await fetch(`${at}/api/me`, { method: "POST", body: "{}" })).status).toBe(401);
  const bad = await fetch(`${at}/api/me`, { method: "POST", headers: c, body: JSON.stringify({ username: " " }) });
  expect([bad.status, ((await bad.json()) as { error: string }).error]).toEqual([400, "el nombre no puede quedar vacío"]);
});

test("Salir: the session ends, both cookies go (Secure behind https), Rust told; the rest still goes to Rust", async () => {
  told.length = 0;
  const { token } = await accounts.signIn(6, "ana", "");
  const r = await fetch(`${at}/api/logout`, { method: "POST", headers: { cookie: `vs_session=${token}`, "x-forwarded-proto": "https" } });
  expect(r.headers.getSetCookie()).toEqual(["capikoma=; Path=/capikoma/; HttpOnly; SameSite=Strict; Secure; Max-Age=0", "vs_session=; Path=/capikoma/; HttpOnly; SameSite=Strict; Secure; Max-Age=0"]);
  expect(await accounts.byToken(token)).toBeNull();
  expect(told).toEqual(["accounts"]);
  expect(await (await fetch(`${at}/api/project?p=x`)).json()).toEqual({ rust: "/capikoma/api/project" });
});
