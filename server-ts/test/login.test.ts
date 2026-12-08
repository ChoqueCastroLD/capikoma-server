import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Accounts, sha256Hex } from "../src/accounts";
import { app } from "../src/app";
import { Capibara } from "../src/capibara";
import { db } from "../src/db";
import { Links } from "../src/links";
import { migrate } from "../src/schema";
import { State } from "../src/state";

// Capibara and Rust stand-ins: what Capibara was asked, what Rust was told and what reached it.
const dir = mkdtempSync(join(tmpdir(), "capikoma-login-"));
const p = db(`file:${join(dir, "t.db")}`);
const accounts = new Accounts(p);
const [links, state] = [new Links(p), new State(p)];
const asked: { path: string; token: string | null; ip: string | null; body: Record<string, unknown> }[] = [];
const told: Record<string, unknown>[] = [];
const reachedRust: string[] = [];
const mailed: { to: string; subject: string; text: string; host: string; port: number }[] = [];
let capibara: ReturnType<typeof Bun.serve>;
let rust: ReturnType<typeof Bun.serve>;
let front: ReturnType<ReturnType<typeof app>["listen"]>;
let at = "";

beforeAll(async () => {
  await migrate(p, "migrations");
  capibara = Bun.serve({
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      const body = (await req.json()) as Record<string, unknown>;
      asked.push({ path: url.pathname, token: req.headers.get("authorization"), ip: req.headers.get("x-capikoma-ip"), body });
      if (url.pathname.endsWith("/logout")) return Response.json({ status: true });
      // (Capibara's «sin_cuenta», to this server only: an email with no Capibara account; ana's and otra's are accounts)
      if (url.pathname.endsWith("/codigo") && String(body.identificador).includes("@") && !["ana@correo.com", "otra@correo.com"].includes(String(body.identificador).toLowerCase()))
        return Response.json({ status: false, kind: "sin_cuenta", errorType: "sin_cuenta", errorCode: "capikoma.sin_cuenta", message: "Ese correo no tiene cuenta en Capibara" });
      if (url.pathname.endsWith("/codigo")) return body.identificador === "lento" ? Response.json({ errorType: "demasiados_intentos", message: "", retryAfterSeconds: 90 }, { status: 429 }) : Response.json({ status: true });
      if (body.codigo !== "123456") return Response.json({ status: false, errorType: "codigo_invalido", message: "" });
      return Response.json({ status: true, sesion: "cap-sesion", usuario: { id: 77, username: "ana", avatar: "https://x/a.webp" } });
    },
  });
  rust = Bun.serve({
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      if (url.pathname === "/capikoma/internal/changed") {
        told.push((await req.json()) as Record<string, unknown>);
        return Response.json({ ok: true });
      }
      reachedRust.push(`${url.pathname} ${await req.text()}`);
      return Response.json({ ok: true, way: "capikoma" });
    },
  });
  writeFileSync(join(dir, ".capibara_service"), `CAPIBARA_API_URL=http://127.0.0.1:${capibara.port}\nCAPIKOMA_SERVICIO_TOKEN=svc\n`);
  front = app({ base: `http://127.0.0.1:${rust.port}` }, accounts, {} as never, {} as never, links, {} as never, state, "k", {
    capibara: new Capibara(dir),
    links,
    state,
    sent: async (smtp, to, subject, text) => {
      mailed.push({ to, subject, text, host: smtp.host, port: smtp.port });
      return to !== "rebota@correo.com";
    },
  }).listen(0);
  at = `http://127.0.0.1:${front.server!.port}/capikoma`;
});
afterAll(async () => {
  front.stop();
  rust.stop();
  capibara.stop();
  await p.$disconnect();
  rmSync(dir, { recursive: true, force: true });
});

const post = (path: string, body: unknown, headers: Record<string, string> = {}) =>
  fetch(`${at}${path}`, { method: "POST", headers: { "content-type": "application/json", "x-forwarded-for": "203.0.113.9", "x-forwarded-proto": "https", "x-capikoma-app": "3.76.12", ...headers }, body: JSON.stringify(body) });

test("the code asked of Capibara with the service token and the person's address; its refusals in the app's words", async () => {
  expect(await (await post("/api/login/code", { identificador: " ana ", idioma: "pt" })).json()).toEqual({ ok: true, way: "capibara" });
  expect(asked[0]).toEqual({ path: "/api/capikoma/login/codigo", token: "Bearer svc", ip: "203.0.113.9", body: { identificador: "ana", idioma: "pt" } });
  const slow = await post("/api/login/code", { identificador: "lento" });
  expect([slow.status, await slow.json()]).toEqual([429, { error: "Demasiados intentos. Espera 2 minutos y vuelve a intentarlo." }]);
  const empty = await post("/api/login/code", { identificador: "  " });
  expect([empty.status, await empty.json()]).toEqual([400, { error: "Escribe tu correo o tu usuario de Capibara." }]);
  const old = await post("/api/login/code", { identificador: "ana" }, { "x-capikoma-app": "3.55.0" });
  expect(old.status).toBe(426);
});

test("the code typed: the account and its session here, the Capibara session kept, the email noted, Rust told", async () => {
  // (as production had it: `{}` from the import of an empty file, which must count as none, not block the list)
  await state.put("capibara-emails", {});
  const bad = await post("/api/login/verify", { identificador: "ana@correo.com", codigo: "000000" });
  expect([bad.status, await bad.json()]).toEqual([402, { error: "Ese código no sirve. Revísalo o pide otro." }]);
  const r = await post("/api/login/verify", { identificador: "Ana@Correo.com", codigo: " 123456 " });
  const j = (await r.json()) as { user: { id: number; username: string; imageUrl: string } };
  expect([j.user.username, j.user.imageUrl]).toEqual(["ana", `api/avatar/${j.user.id}`]);
  const cookie = r.headers.getSetCookie()[0]!;
  expect(cookie).toMatch(/^vs_session=[0-9a-f]{64}; Path=\/capikoma\/; HttpOnly; SameSite=Strict; Secure; Max-Age=2592000$/);
  expect(r.headers.get("cache-control")).toBe("no-store");
  expect((await accounts.byToken(cookie.split(";")[0]!.split("=")[1]!))?.id).toBe(j.user.id);
  expect((await links.all())[String(j.user.id)]).toMatchObject({ sesion: "cap-sesion", capibara_id: 77, username: "ana", scan: null });
  expect(await state.get("capibara-emails")).toEqual([sha256Hex("ana@correo.com")]);
  expect(told).toEqual([{ what: "signed-in", user: j.user.id, own: false }]);
});

test("an email Capibara says has no account («sin_cuenta»), on a server that mails codes: a Capikoma code, the account by its email, Rust told", async () => {
  writeFileSync(join(dir, ".capibara_service"), `CAPIBARA_API_URL=http://127.0.0.1:${capibara.port}\nCAPIKOMA_SERVICIO_TOKEN=svc\nCAPIKOMA_SMTP_HOST=smtp.test\nCAPIKOMA_SMTP_PORT=465\nCAPIKOMA_MAIL_FROM=capikoma@correo.test\n`);
  const n = asked.length;
  told.length = 0;
  expect(await (await post("/api/login/code", { identificador: "Nueva@Correo.com" })).json()).toEqual({ ok: true, way: "capikoma" });
  expect(mailed.map((m) => [m.to, m.host, m.port])).toEqual([["nueva@correo.com", "smtp.test", 465]]);
  const code = mailed[0]!.subject.split(": ")[1]!;
  expect(code).toMatch(/^[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}$/);
  expect(mailed[0]!.text).toContain(`    ${code}\r\n`);
  const wrong = await post("/api/login/verify", { identificador: "nueva@correo.com", codigo: "AAAA-AAAA" });
  expect([wrong.status, await wrong.json()]).toEqual([402, { error: "Ese código no sirve. Revísalo o pide otro." }]);
  const r = await post("/api/login/verify", { identificador: "nueva@correo.com", codigo: code.replace("-", "").toLowerCase() });
  const j = (await r.json()) as { user: { id: number; username: string } };
  expect(j.user.username).toBe("nueva");
  expect(r.headers.getSetCookie()[0]).toStartWith("vs_session=");
  expect(told).toEqual([{ what: "signed-in", user: j.user.id, own: true }]);
  // (the code is used up: typed again, it doesn't serve)
  const again = await post("/api/login/verify", { identificador: "nueva@correo.com", codigo: code });
  // (asked of Capibara: the code, whose answer was «sin_cuenta», and the used-up code typed again)
  expect(asked.length).toBe(n + 2);
  expect(again.status).toBe(402);
  // (a mail that bounced, said; one Capibara signed in with, or one the person says is Capibara's: Capibara's way)
  const bounced = await post("/api/login/code", { identificador: "rebota@correo.com" });
  expect([bounced.status, await bounced.json()]).toEqual([503, { error: "No se pudo mandar el correo. Intenta de nuevo en unos minutos." }]);
  await post("/api/login/code", { identificador: "ana@correo.com" });
  await post("/api/login/code", { identificador: "otra@correo.com", capibara: true });
  expect(asked.slice(n + 2).map((a) => a.body.identificador)).toEqual(["rebota@correo.com", "ana@correo.com", "otra@correo.com"]);
  expect(reachedRust).toEqual([]);
});

test("Capibara's refusals with no words of their own: ours (the waitlist)", async () => {
  const { reason } = await import("../src/capibara");
  expect(reason("scan_no_habilitado", "", null)).toContain("lista de espera");
  expect(reason("x", "  Dicho por Capibara ", 30)).toBe("Dicho por Capibara Espera 30 segundos y vuelve a intentarlo.");
});

test("too many tries with one email: told to wait", async () => {
  for (let i = 0; i < 5; i++) await post("/api/login/code", { identificador: "mucho@correo.com" }, { "x-forwarded-for": `198.51.100.${i}` });
  const r = await post("/api/login/code", { identificador: "mucho@correo.com" }, { "x-forwarded-for": "198.51.100.99" });
  expect([r.status, await r.json()]).toEqual([429, { error: "Demasiados intentos con este correo. Espera 15 minutos y vuelve a intentarlo." }]);
});

test("Salir en todos los equipos: Capibara told with the person's session, the link forgotten, every session gone, Rust told", async () => {
  const r = await post("/api/login/verify", { identificador: "ana", codigo: "123456" });
  const t1 = r.headers.getSetCookie()[0]!.split(";")[0]!.split("=")[1]!;
  const { user } = (await r.json()) as { user: { id: number } };
  const t2 = (await accounts.signIn(77, "ana", "")).token;
  told.length = 0;
  const n = asked.length;
  const out = await fetch(`${at}/api/logout/all`, { method: "POST", headers: { cookie: `vs_session=${t1}` } });
  expect(out.headers.getSetCookie().map((c) => c.split(";")[0])).toEqual(["capikoma=", "vs_session="]);
  expect(asked.slice(n).map((a) => [a.path, a.body.sesion])).toEqual([["/api/capikoma/logout", "cap-sesion"]]);
  expect((await links.all())[String(user.id)]).toBeUndefined();
  expect([await accounts.byToken(t1), await accounts.byToken(t2)]).toEqual([null, null]);
  expect(told).toEqual([{ what: "signed-out", user: user.id }]);
  expect((await fetch(`${at}/api/logout/all`, { method: "POST" })).status).toBe(401);
});

import { fromOf } from "../src/mailcode";
test("the sender in either form: a bare address, or a name and the address in <>", () => {
  expect(fromOf("no-reply@capichan.com")).toEqual({ address: "no-reply@capichan.com", name: "Capikoma" });
  expect(fromOf("Capikoma <no-reply@capichan.com>")).toEqual({ address: "no-reply@capichan.com", name: "Capikoma" });
  expect(fromOf('"Equipo Capikoma" <a@b.com> ')).toEqual({ address: "a@b.com", name: "Equipo Capikoma" });
});
