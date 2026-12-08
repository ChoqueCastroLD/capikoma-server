/**
 * The Groups' routes and the scan a person works on (capibara.rs's, moved here): the rules are grouprules.ts on the
 * state groups.ts keeps; where the person stands with Capibara and their view (scans, balances) are asked of Rust
 * (`/internal/view`: its permissions read the works and what they spent), and Rust is told what changed before the answer.
 */
import { Elysia } from "elysia";
import { type Accounts, type UserJson } from "./accounts";
import { emailOf } from "./capibara";
import type { Groups, GroupsJson } from "./groups";
import * as R from "./grouprules";
import type { Links } from "./links";
import { NOT_SENT, send, type Smtp } from "./mailcode";
import type { Upstream } from "./proxy";
import { cookie, publicUser, told } from "./routes";

export const CANT_CHECK = "No se pudo comprobar tu acceso con Capibara Traductor. Intenta de nuevo en unos minutos.";
const NO_ACCOUNT = "La clave de administrador no tiene cuenta de Capibara Traductor. Entra con tu cuenta.";
const NO_INVITE_MAIL = "Invitar por correo aún no está disponible en este servidor. Copia el enlace y compártelo.";

/** The mail inviting `to` to a Group (mailcode.rs `invitation`). */
export function invitation(who: string, group: string, link: string) {
  return {
    subject: `${who} te invita a «${group}» en Capikoma`,
    text: `${who} te invita a su grupo «${group}» en Capikoma.\r\n\r\nEntra en Capikoma con este correo y ya estarás dentro. Si entras con otra cuenta, pega este enlace en Unirme a un grupo:\r\n\r\n    ${link}\r\n\r\nLa invitación vence en 7 días. Si no conoces a quien te invita, ignora este correo.\r\n`,
  };
}

export type GroupsWay = { groups: Groups; links: Links; smtp: () => Smtp | null; sent?: typeof send };

export function groupsRoutes(up: Upstream, accounts: Accounts, key: string, way: GroupsWay, base = process.env.CAPIKOMA_BASE_PATH ?? "/capikoma") {
  const fail = (status: number, error: string) => Response.json({ error }, { status });
  const sendMail = way.sent ?? send;
  /** Rust's word on where the person stands, and their view. */
  const rustView = async (user: number): Promise<{ standing: string; view?: Record<string, unknown> }> => {
    const r = await fetch(`${up.base}${base}/internal/view?user=${user}`, { headers: { "x-capikoma-internal": key } });
    if (!r.ok) throw new Error(`Rust view: ${r.status}`);
    return (await r.json()) as { standing: string; view?: Record<string, unknown> };
  };
  /** The person of the session, standing with Capibara; else the answer to give. */
  const who = async (request: Request): Promise<UserJson | Response> => {
    const t = cookie(request, "vs_session");
    const u = t ? await accounts.byToken(t) : null;
    if (!u) return cookie(request, "capikoma") ? fail(403, NO_ACCOUNT) : fail(401, "login required");
    const s = await rustView(u.id);
    if (s.standing === "gone") return fail(401, "login required");
    if (s.standing !== "known") return fail(503, CANT_CHECK);
    return u;
  };
  /** The Groups changed: kept, Rust told. */
  const keep = async (f: GroupsJson) => {
    const out = await way.groups.put(f);
    for (const o of out) console.warn(`groups: ${o}`);
    await told(up, base, key, "groups");
  };
  /** The scan or Group the person works on (capibara.rs `set_current`): their Capibara link's, or the Groups' `here`. */
  const setCurrent = async (f: GroupsJson, user: number, scan: number): Promise<"links" | "groups"> => {
    const all = await way.links.all();
    const l = all[String(user)];
    if (l) {
      l.scan = scan;
      await way.links.put(all);
      return "links";
    }
    f.here[String(user)] = scan;
    return "groups";
  };
  const view = async (user: number) => (await rustView(user)).view ?? { scans: [], scan: null, gate: "unknown" };
  const groupJson = async (request: Request, f: GroupsJson, id: number, user: number) => {
    const { group: g, invites } = R.view(f, id, user, Date.now());
    const people = (await accounts.all()).users;
    const host = request.headers.get("x-forwarded-host") ?? request.headers.get("host") ?? "localhost";
    const proto = request.headers.get("x-forwarded-proto") ?? (host.startsWith("localhost") || host.startsWith("127.") ? "http" : "https");
    const link = (t: string) => `${proto}://${host}${base}/unirse/${t}`;
    const me = g.members.find((m) => m.user === user);
    return {
      id: g.id,
      scan: R.scanId(g.id),
      nombre: g.name,
      esDueno: g.owner === user,
      puedeInvitar: !!me?.invitar,
      miembros: g.members.map((m) => {
        const p = people.find((p) => p.id === m.user);
        return { id: m.user, nombre: p ? p.slug || p.username : "", imageUrl: p ? publicUser(p).imageUrl : null, usar: m.usar, gastar: m.gastar, invitar: m.invitar, esDueno: m.user === g.owner };
      }),
      enlace: invites.find((i) => i.email == null) ? link(invites.find((i) => i.email == null)!.token) : null,
      invitaciones: invites.filter((i) => i.email != null).map((i) => ({ id: i.id, correo: i.email, vence: i.exp })),
    };
  };
  /** A rule's refusal or mistake, said: 403 for a refusal, 400 for a mistake to fix. */
  const said = (e: unknown, refusals = true) => {
    if (e instanceof R.GroupError) return fail(refusals && e.refused ? 403 : 400, e.message);
    throw e;
  };
  const body = async (request: Request) => {
    try {
      return (await request.json()) as Record<string, unknown>;
    } catch {
      return {};
    }
  };
  return (
    new Elysia({ prefix: base })
      // the scan the person works on, remembered
      .post("/api/scan", async ({ request }) => {
        const u = await who(request);
        if (u instanceof Response) return u;
        const id = Number((await body(request)).id);
        const v = await view(u.id);
        const s = ((v.scans as { id: number; puedeUsar?: boolean }[]) ?? []).find((s) => s.id === id);
        if (!s) return fail(404, "Ese scan ya no está en tu lista.");
        if (!s.puedeUsar) return fail(403, "No tienes permiso para usar Capikoma en ese scan.");
        const f = await way.groups.all();
        const what = await setCurrent(f, u.id, id);
        if (what === "groups") await keep(f);
        else await told(up, base, key, "links");
        return view(u.id);
      })
      .post("/api/groups", async ({ request }) => {
        const u = await who(request);
        if (u instanceof Response) return u;
        const f = await way.groups.all();
        let g;
        try {
          g = R.create(f, u.id, String((await body(request)).nombre ?? ""), Date.now());
        } catch (e) {
          return said(e, false);
        }
        if ((await setCurrent(f, u.id, R.scanId(g.id))) === "links") await told(up, base, key, "links");
        await keep(f);
        console.log(`group ${g.id} made by account ${u.id}`);
        return view(u.id);
      })
      .post("/api/groups/join", async ({ request }) => {
        const u = await who(request);
        if (u instanceof Response) return u;
        const f = await way.groups.all();
        let g;
        try {
          g = R.join(f, u.id, String((await body(request)).invitacion ?? ""), Date.now());
        } catch (e) {
          return said(e, false);
        }
        if ((await setCurrent(f, u.id, R.scanId(g.id))) === "links") await told(up, base, key, "links");
        await keep(f);
        console.log(`group ${g.id}: account ${u.id} joined`);
        return view(u.id);
      })
      .get("/api/groups/:id", async ({ request, params }) => {
        const u = await who(request);
        if (u instanceof Response) return u;
        try {
          return await groupJson(request, await way.groups.all(), Number(params.id), u.id);
        } catch (e) {
          return said(e);
        }
      })
      .post("/api/groups/:id/invites", async ({ request, params }) => {
        const u = await who(request);
        if (u instanceof Response) return u;
        const id = Number(params.id);
        const typed = String((await body(request)).correo ?? "").trim();
        const email = typed ? emailOf(typed) : null;
        if (typed && !email) return fail(400, "Escribe un correo válido.");
        const smtp = email ? way.smtp() : null;
        if (email && !smtp) return fail(503, NO_INVITE_MAIL);
        const f = await way.groups.all();
        let inv;
        try {
          inv = R.invite(f, id, u.id, email, Date.now());
        } catch (e) {
          return said(e);
        }
        if (email && smtp) {
          const host = request.headers.get("x-forwarded-host") ?? request.headers.get("host") ?? "localhost";
          const proto = request.headers.get("x-forwarded-proto") ?? (host.startsWith("localhost") || host.startsWith("127.") ? "http" : "https");
          const g = f.groups.find((g) => g.id === id)!;
          const m = invitation(u.slug || u.username, g.name, `${proto}://${host}${base}/unirse/${inv.token}`);
          // (not sent: not kept, nothing waits for it)
          if (!(await sendMail(smtp, email, m.subject, m.text))) return fail(503, NOT_SENT);
          console.log(`group ${id}: invitation ${inv.id} mailed by account ${u.id}`);
        }
        await keep(f);
        return groupJson(request, f, id, u.id);
      })
      .delete("/api/groups/:id/invites/:invite", async ({ request, params }) => {
        const u = await who(request);
        if (u instanceof Response) return u;
        const f = await way.groups.all();
        try {
          R.revoke(f, Number(params.id), u.id, Number(params.invite));
        } catch (e) {
          return said(e);
        }
        await keep(f);
        return groupJson(request, f, Number(params.id), u.id);
      })
      .put("/api/groups/:id/members/:user", async ({ request, params }) => {
        const u = await who(request);
        if (u instanceof Response) return u;
        const b = await body(request);
        const f = await way.groups.all();
        try {
          R.setMember(f, Number(params.id), u.id, Number(params.user), b.usar === true, b.gastar === true, b.invitar === true);
        } catch (e) {
          return said(e);
        }
        await keep(f);
        return groupJson(request, f, Number(params.id), u.id);
      })
      .delete("/api/groups/:id/members/:user", async ({ request, params }) => {
        const u = await who(request);
        if (u instanceof Response) return u;
        const [id, member] = [Number(params.id), Number(params.user)];
        const f = await way.groups.all();
        try {
          R.remove(f, id, u.id, member);
        } catch (e) {
          return said(e);
        }
        await keep(f);
        console.log(`group ${id}: account ${member} out (by account ${u.id})`);
        return member === u.id ? view(u.id) : groupJson(request, f, id, u.id);
      })
  );
}
