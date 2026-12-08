import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Accounts } from "../src/accounts";
import { app } from "../src/app";
import { Capibara } from "../src/capibara";
import { db } from "../src/db";
import { Groups } from "../src/groups";
import { Links } from "../src/links";
import { migrate } from "../src/schema";
import { State } from "../src/state";

// Rust stand-in: where each person stands (`standing` set by the test) and a view made of the Groups as kept.
const dir = mkdtempSync(join(tmpdir(), "capikoma-grt-"));
const p = db(`file:${join(dir, "t.db")}`);
const [accounts, groups, links, state] = [new Accounts(p), new Groups(p), new Links(p), new State(p)];
const told: string[] = [];
const standing: Record<number, string> = {};
const mailed: { to: string; subject: string; text: string }[] = [];
let smtpOn = true;
let rust: ReturnType<typeof Bun.serve>;
let front: ReturnType<ReturnType<typeof app>["listen"]>;
let at = "";

beforeAll(async () => {
  await migrate(p, "migrations");
  await groups.put({ next: 0, groups: [], here: {}, own: [], invites: [], next_invite: 0 });
  rust = Bun.serve({
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      if (url.pathname === "/capikoma/internal/changed") {
        told.push(((await req.json()) as { what: string }).what);
        return Response.json({ ok: true });
      }
      if (url.pathname === "/capikoma/internal/view") {
        const user = Number(url.searchParams.get("user"));
        const st = standing[user] ?? "known";
        if (st !== "known") return Response.json({ standing: st });
        const f = await groups.all();
        const scans = f.groups.filter((g) => g.members.some((m) => m.user === user)).map((g) => ({ id: -g.id, nombre: g.name, puedeUsar: true, grupo: true }));
        const l = (await links.all())[String(user)];
        return Response.json({ standing: "known", view: { scans: [...(l ? [{ id: 12, nombre: "Scan 12", puedeUsar: true }, { id: 13, nombre: "Scan 13", puedeUsar: false }] : []), ...scans], scan: l ? l.scan : (f.here[String(user)] ?? null), gate: "in" } });
      }
      return Response.json({ rust: url.pathname });
    },
  });
  front = app({ base: `http://127.0.0.1:${rust.port}` }, accounts, {} as never, {} as never, links, {} as never, state, "k", {
    capibara: new Capibara(dir),
    links,
    state,
    groups,
    smtp: () => (smtpOn ? { host: "smtp.test", port: 465, user: "", pass: "", from: "capikoma@x.test", name: "Capikoma" } : null),
    sent: async (_s, to, subject, text) => {
      mailed.push({ to, subject, text });
      return true;
    },
  }).listen(0);
  at = `http://127.0.0.1:${front.server!.port}/capikoma`;
});
afterAll(async () => {
  front.stop();
  rust.stop();
  await p.$disconnect();
  rmSync(dir, { recursive: true, force: true });
});

const as = (token: string) => (method: string, path: string, body?: unknown) =>
  fetch(`${at}${path}`, { method, headers: { cookie: `vs_session=${token}`, "content-type": "application/json", "x-forwarded-host": "capichan.test", "x-forwarded-proto": "https" }, body: body === undefined ? undefined : JSON.stringify(body) });

test("a Group made, an invitation by link and by email, members changed and out; Rust told each time", async () => {
  const bea = await accounts.signInEmail("bea@correo.com");
  const ana = await accounts.signInEmail("ana@correo.com");
  const B = as(bea.token);
  const A = as(ana.token);
  const v = (await (await B("POST", "/api/groups", { nombre: "Los del sótano" })).json()) as { scan: number; scans: { id: number }[] };
  expect([v.scan, v.scans.map((s) => s.id)]).toEqual([-1, [-1]]);
  expect(told).toEqual(["groups"]);
  const bad = await B("POST", "/api/groups", { nombre: "x" });
  expect([bad.status, ((await bad.json()) as { error: string }).error]).toEqual([400, "El nombre del grupo necesita al menos 2 letras."]);
  // (the link, the same twice; ana joins with it and is on it)
  const g1 = (await (await B("POST", "/api/groups/1/invites", {})).json()) as { enlace: string; esDueno: boolean; miembros: unknown[] };
  expect(g1.enlace).toMatch(/^https:\/\/capichan\.test\/capikoma\/unirse\/[A-HJ-NP-Z2-9]{4}(-[A-HJ-NP-Z2-9]{4}){3}$/);
  expect(((await (await B("POST", "/api/groups/1/invites", {})).json()) as { enlace: string }).enlace).toBe(g1.enlace);
  expect(((await (await A("POST", "/api/groups/join", { invitacion: g1.enlace })).json()) as { scan: number }).scan).toBe(-1);
  expect((await A("GET", "/api/groups/1")).status).toBe(200);
  expect((await A("POST", "/api/groups/1/invites", {})).status).toBe(403);
  // (by email: mailed with the link; no SMTP said plainly; a bad email said)
  const g2 = (await (await B("POST", "/api/groups/1/invites", { correo: "Carl@Correo.com" })).json()) as { invitaciones: { correo: string }[] };
  expect(g2.invitaciones.map((i) => i.correo)).toEqual(["carl@correo.com"]);
  expect([mailed[0]!.to, mailed[0]!.subject]).toEqual(["carl@correo.com", "bea te invita a «Los del sótano» en Capikoma"]);
  expect(mailed[0]!.text).toContain("https://capichan.test/capikoma/unirse/");
  expect((await B("POST", "/api/groups/1/invites", { correo: "no es" })).status).toBe(400);
  smtpOn = false;
  expect((await B("POST", "/api/groups/1/invites", { correo: "dani@correo.com" })).status).toBe(503);
  smtpOn = true;
  // (what ana may do: the owner's; then ana leaves, back to her view)
  const ana_id = ana.user.id;
  const set = (await (await B("PUT", `/api/groups/1/members/${ana_id}`, { usar: true, gastar: true, invitar: false })).json()) as { miembros: { id: number; gastar: boolean }[] };
  expect(set.miembros.find((m) => m.id === ana_id)!.gastar).toBe(true);
  expect((await A("PUT", `/api/groups/1/members/${bea.user.id}`, { usar: false, gastar: false, invitar: false })).status).toBe(403);
  const left = (await (await A("DELETE", `/api/groups/1/members/${ana_id}`)).json()) as { scans: unknown[] };
  expect(left.scans).toEqual([]);
  expect((await A("GET", "/api/groups/1")).status).toBe(403);
});

test("the scan chosen: one of theirs they may use; the link's for a Capibara account; Rust told", async () => {
  const ana = await accounts.signIn(5, "ana", "");
  await links.put({ ...(await links.all()), [String(ana.user.id)]: { sesion: "s", capibara_id: 5, username: "ana", avatar: "", scan: 12, team: null } });
  told.length = 0;
  const S = as(ana.token);
  expect(((await (await S("POST", "/api/scan", { id: 12 })).json()) as { scan: number }).scan).toBe(12);
  expect(told).toEqual(["links"]);
  expect((await S("POST", "/api/scan", { id: 13 })).status).toBe(403);
  expect((await S("POST", "/api/scan", { id: 99 })).status).toBe(404);
});

test("a session Capibara let go: login required; one that can't be checked: said", async () => {
  const x = await accounts.signIn(6, "x", "");
  standing[x.user.id] = "gone";
  expect((await as(x.token)("POST", "/api/groups", { nombre: "Uno" })).status).toBe(401);
  standing[x.user.id] = "unknown";
  expect((await as(x.token)("POST", "/api/groups", { nombre: "Uno" })).status).toBe(503);
  expect((await fetch(`${at}/api/groups`, { method: "POST", body: "{}" })).status).toBe(401);
});
