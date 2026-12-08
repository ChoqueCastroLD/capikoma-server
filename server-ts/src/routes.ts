/**
 * The routes this server answers itself (the rest go to Rust: proxy.ts), moved here one group at a time
 * (checklist-velocidad §4). Each change of what Rust keeps a copy of is told to it (`/internal/changed`) before the
 * answer goes, so the next request, wherever it lands, sees it.
 */
import { Elysia } from "elysia";
import { AccountError, type Accounts, sha256Hex, SESSION_DAYS, type UserJson } from "./accounts";
import { type Capibara, clientIp, DOWN, emailOf, NOT_SET_UP, REFUSED, tooOld, UNREACHABLE, UPDATE, whoSays } from "./capibara";
import type { Groups } from "./groups";
import { joinByEmail, markOwn } from "./grouprules";
import type { Links } from "./links";
import { MailCodes, message, NO_SMTP, NOT_SENT, said as mailSaid, send, type Smtp, smtpOf } from "./mailcode";
import { pass, type Upstream } from "./proxy";
import type { State } from "./state";

/** A cookie's value in a request. */
export function cookie(req: Request, name: string): string | null {
  for (const part of (req.headers.get("cookie") ?? "").split(";")) {
    const [k, ...v] = part.trim().split("=");
    if (k === name) return v.join("=");
  }
  return null;
}

/** As api.rs `cookie_attrs`: under the base path, http-only, same site; Secure when the person came by https. */
export function cookieAttrs(req: Request, base: string): string {
  const https = (req.headers.get("x-forwarded-proto") ?? "").toLowerCase() === "https";
  return `Path=${base}/; HttpOnly; SameSite=Strict${https ? "; Secure" : ""}`;
}

/** As accounts.rs `User::public`: what the app shows of a person. */
export function publicUser(u: UserJson) {
  const imageUrl = u.photo != null ? `api/avatar/${u.id}?v=${u.photo}` : u.image_url != null ? `api/avatar/${u.id}` : null;
  return { id: u.id, username: u.username, slug: u.slug, imageUrl, created: u.created, lastSeen: u.last_seen };
}

/** Rust told that `what` changed here (with what it needs to know of it), waited for. */
export async function told(up: Upstream, base: string, key: string, what: string, more: Record<string, unknown> = {}): Promise<void> {
  try {
    const r = await fetch(`${up.base}${base}/internal/changed`, { method: "POST", headers: { "x-capikoma-internal": key, "content-type": "application/json" }, body: JSON.stringify({ what, ...more }) });
    if (!r.ok) console.error(`telling Rust ${what} changed: ${r.status}`);
  } catch (e) {
    console.error(`telling Rust ${what} changed: ${e}`);
  }
}

/** What the way in needs besides the accounts (`mail`: the codes mailed, in memory; `sent`: how a mail goes, a test's own). */
export type WayIn = { capibara: Capibara; links: Links; state: State; groups?: Groups; mail?: MailCodes; sent?: typeof send; smtp?: () => Smtp | null };

type CodeBody = { identificador: string; codigo: string; idioma: string; capibara: boolean };
async function codeBody(req: Request): Promise<CodeBody> {
  let v: Record<string, unknown> = {};
  try {
    v = (await req.json()) as Record<string, unknown>;
  } catch {
    v = {};
  }
  return { identificador: String(v.identificador ?? ""), codigo: String(v.codigo ?? ""), idioma: String(v.idioma ?? ""), capibara: v.capibara === true };
}
const withIdioma = (b: Record<string, unknown>, idioma: string) => (["es", "en", "pt"].includes(idioma) ? { ...b, idioma } : b);

export function routes(up: Upstream, accounts: Accounts, key: string, way: WayIn | null = null, base = process.env.CAPIKOMA_BASE_PATH ?? "/capikoma") {
  const fail = (status: number, error: string) => Response.json({ error }, { status });
  /** The emails (hashed) Capibara accounts signed in with: those go Capibara's way. Kept as `{}` by the import of an
   * empty file, it read as none for ever and nothing was added: every email went our way. */
  const capibaraEmails = async (): Promise<string[]> => {
    const v = way ? await way.state.get("capibara-emails") : null;
    return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
  };
  /** The email typed, when a code of ours may be mailed to it (mailcode.ts): no Capibara account here signed in with it. */
  const ourWay = async (b: CodeBody): Promise<string | null> => {
    if (!way?.capibara.setting("CAPIKOMA_SMTP_HOST")) return null;
    const e = emailOf(b.identificador);
    if (!e || b.capibara) return null;
    return (await capibaraEmails()).includes(sha256Hex(e)) ? null : e;
  };
  const mail = way?.mail ?? new MailCodes();
  const sendMail = way?.sent ?? send;
  const smtp = (): Smtp | null => (way ? smtpOf(way.capibara) : null);
  /** Signed in with `email`: the invitations sent to it taken (`own`: an account that stands by its Groups alone). */
  const joinedByEmail = async (user: number, email: string, own: boolean) => {
    if (!way?.groups) return;
    const f = await way.groups.all();
    if (own) markOwn(f, user);
    const joined = joinByEmail(f, user, email, Date.now());
    if (own || joined.length) await way.groups.put(f);
  };
  /** The session opened: our cookie on the answer with the person. */
  const signedIn = (request: Request, user: UserJson, token: string) => {
    console.log(`signed in: ${user.slug || user.username}`);
    const h = new Headers({ "content-type": "application/json", "cache-control": "no-store" });
    h.append("set-cookie", `vs_session=${token}; ${cookieAttrs(request, base)}; Max-Age=${SESSION_DAYS * 86_400}`);
    return new Response(JSON.stringify({ user: publicUser(user) }), { headers: h });
  };
  return (
    new Elysia({ prefix: base })
      // ---- the way in: through Capibara, or a Capikoma code by email for an email no Capibara account signed in with
      .post("/api/login/code", async ({ request, server }) => {
        if (!way) return pass(request, up, server?.requestIP(request)?.address ?? null);
        if (tooOld(request)) return fail(426, UPDATE);
        const b = await codeBody(request.clone() as Request);
        const id = b.identificador.trim();
        if (!id) return fail(400, "Escribe tu correo o tu usuario de Capibara.");
        // (an email goes to Capibara first: its own code when it's an account's; «sin_cuenta», only to this server, and
        // ours goes instead. Capibara down: ours for an email no Capibara account signed in with here)
        const email = await ourWay(b);
        const ours = async (e: string) => {
          const s = smtp();
          if (!s) return fail(DOWN, NO_SMTP);
          const code = mail.codeFor(e, clientIp(request));
          if (!code) return fail(429, mailSaid["too-many"]);
          const m = message(code);
          if (!(await sendMail(s, e, m.subject, m.text))) return fail(DOWN, NOT_SENT);
          return { ok: true, way: "capikoma" };
        };
        const said = await way.capibara.call(false, "/api/capikoma/login/codigo", null, clientIp(request), withIdioma({ identificador: id }, b.idioma));
        if (said == null) return email ? ours(email) : fail(DOWN, NOT_SET_UP);
        if (said === "unavailable") return email ? ours(email) : fail(DOWN, UNREACHABLE);
        if ("no" in said && said.no.kind === "sin_cuenta") {
          const e = emailOf(id);
          return e && way.capibara.setting("CAPIKOMA_SMTP_HOST") ? ours(e) : fail(DOWN, NO_SMTP);
        }
        if ("no" in said) return whoSays(said.no.kind === "demasiados_intentos" ? 429 : 200, said.no.kind, said.no.message, said.no.wait);
        // (Capibara's code is on its way: a code of ours asked before for this email no longer counts)
        if (email) mail.forget(email);
        return { ok: true, way: "capibara" };
      })
      .post("/api/login/verify", async ({ request, server }) => {
        if (!way) return pass(request, up, server?.requestIP(request)?.address ?? null);
        if (tooOld(request)) return fail(426, UPDATE);
        const b = await codeBody(request.clone() as Request);
        const [id, code] = [b.identificador.trim(), b.codigo.trim()];
        if (!id || !code) return fail(400, "Escribe el código que te llegó al correo.");
        const own = await ourWay(b);
        if (own && mail.waiting(own)) {
          const no = mail.check(own, clientIp(request), code);
          if (no) return fail(no === "too-many" ? 429 : REFUSED, mailSaid[no]);
          let signed: { user: UserJson; token: string };
          try {
            signed = await accounts.signInEmail(own);
          } catch (e) {
            if (e instanceof AccountError) return fail(400, e.message);
            throw e;
          }
          // (the account stands by its Groups, and joins those that invited the email; Rust told)
          await joinedByEmail(signed.user.id, own, true);
          await told(up, base, key, "signed-in", { user: signed.user.id, own: true });
          return signedIn(request, signed.user, signed.token);
        }
        const said = await way.capibara.call(false, "/api/capikoma/login/verificar", null, clientIp(request), withIdioma({ identificador: id, codigo: code }, b.idioma));
        if (said == null) return fail(DOWN, NOT_SET_UP);
        if (said === "unavailable") return fail(DOWN, UNREACHABLE);
        if ("no" in said) return whoSays(said.no.kind === "demasiados_intentos" ? 429 : 200, said.no.kind, said.no.message, said.no.wait);
        const v = said.yes as { sesion?: unknown; usuario?: { id?: unknown; username?: unknown; avatar?: unknown } };
        const sesion = typeof v.sesion === "string" && v.sesion ? v.sesion : null;
        if (!sesion) return fail(DOWN, UNREACHABLE);
        const capibaraId = Number(v.usuario?.id ?? 0);
        const [username, avatar] = [String(v.usuario?.username ?? ""), String(v.usuario?.avatar ?? "")];
        let signed: { user: UserJson; token: string };
        try {
          signed = await accounts.signIn(capibaraId, username, avatar);
        } catch (e) {
          if (e instanceof AccountError) return fail(400, e.message);
          throw e;
        }
        // (the same account again keeps where it was and what's known of it)
        const all = await way.links.all();
        const was = all[String(signed.user.id)];
        const same = was && was.capibara_id === capibaraId;
        all[String(signed.user.id)] = { sesion, capibara_id: capibaraId, username, avatar, scan: same ? was.scan : null, team: same ? was.team : null };
        await way.links.put(all);
        // (this email is a Capibara account's: it goes Capibara's way from now on)
        const email = emailOf(id);
        if (email) {
          const known = await capibaraEmails();
          const h = sha256Hex(email);
          if (!known.includes(h)) await way.state.put("capibara-emails", [...known, h].sort());
        }
        // (the Groups that invited the email joined; Rust reads again what changed and asks Capibara for the scans)
        if (email) await joinedByEmail(signed.user.id, email, false);
        await told(up, base, key, "signed-in", { user: signed.user.id, own: false });
        return signedIn(request, signed.user, signed.token);
      })
      // Salir: this session ends here; both cookies go
      .post("/api/logout", async ({ request }) => {
        const t = cookie(request, "vs_session");
        if (t) {
          await accounts.signOut(t);
          await told(up, base, key, "accounts");
        }
        const a = cookieAttrs(request, base);
        const h = new Headers({ "content-type": "application/json" });
        h.append("set-cookie", `capikoma=; ${a}; Max-Age=0`);
        h.append("set-cookie", `vs_session=; ${a}; Max-Age=0`);
        return new Response(JSON.stringify({ ok: true }), { headers: h });
      })
      // Salir en todos los equipos: Capibara's session ended there and forgotten here, every session of the account, this one
      .post("/api/logout/all", async ({ request }) => {
        const t = cookie(request, "vs_session");
        const u = t ? await accounts.byToken(t) : null;
        if (!u) return fail(401, "login required");
        if (way) {
          const all = await way.links.all();
          const link = all[String(u.id)];
          if (link) {
            const said = await way.capibara.call(false, "/api/capikoma/logout", null, null, { sesion: link.sesion });
            if (said == null || said === "unavailable" || "no" in said) console.warn(`capibara: logout of account ${u.id} didn't reach Capibara: the session is deleted here anyway`);
            delete all[String(u.id)];
            await way.links.put(all);
          }
        }
        const n = await accounts.signOutAll(u.id);
        console.log(`${u.slug || u.username} signed out on ${n} devices`);
        await told(up, base, key, "signed-out", { user: u.id });
        const a = cookieAttrs(request, base);
        const h = new Headers({ "content-type": "application/json" });
        h.append("set-cookie", `capikoma=; ${a}; Max-Age=0`);
        h.append("set-cookie", `vs_session=; ${a}; Max-Age=0`);
        return new Response(JSON.stringify({ ok: true }), { headers: h });
      })
      // the name the studio sees, changed by the person
      .post("/api/me", async ({ request }) => {
        const t = cookie(request, "vs_session");
        const u = t ? await accounts.byToken(t) : null;
        if (!u) return fail(401, "login required");
        let body: { username?: unknown };
        try {
          body = (await request.json()) as { username?: unknown };
        } catch {
          return fail(400, "Falta el nombre.");
        }
        try {
          const changed = await accounts.setName(u.id, String(body.username ?? ""));
          await told(up, base, key, "accounts");
          return publicUser(changed);
        } catch (e) {
          if (e instanceof AccountError) return fail(400, e.message);
          throw e;
        }
      })
  );
}
