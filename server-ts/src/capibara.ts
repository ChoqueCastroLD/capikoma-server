/**
 * Capibara Traductor, as capibara.rs talks to it: its settings (the environment, else `<root>/.capibara_service`, read
 * each time), a call with the service token, the person's Capibara session and address, and its answer read the same
 * way, with the same words for a refusal.
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

export const DOWN = 503;
export const REFUSED = 402;
export const NOT_SET_UP = "La conexión con Capibara Traductor aún no está configurada en este servidor.";
export const UNREACHABLE = "No se pudo hablar con Capibara Traductor. Intenta de nuevo en unos minutos.";

/** A setting: the environment first, then `.capibara_service`'s `KEY=VALUE` lines. */
export function setting(root: string, name: string): string | null {
  const env = process.env[name]?.trim();
  if (env) return env;
  const path = join(root, ".capibara_service");
  if (!existsSync(path)) return null;
  for (const raw of readFileSync(path, "utf8").split("\n")) {
    const l = raw.trim().replace(/^export /, "");
    const i = l.indexOf("=");
    if (i < 0) continue;
    const v = l.slice(i + 1).trim().replace(/^["']|["']$/g, "");
    if (l.slice(0, i).trim() === name && v) return v;
  }
  return null;
}

export type Said = { yes: Record<string, unknown> } | { no: { kind: string; message: string; wait: number | null } } | "unavailable";

/** As capibara.rs `read_answer`. */
export function readAnswer(status: number, v: Record<string, unknown> | null): Said {
  const s = (k: string) => (typeof v?.[k] === "string" ? (v[k] as string) : "");
  if (status === 429 || status === 401) {
    return { no: { kind: s("errorType") || (status === 429 ? "demasiados_intentos" : "no_autorizado"), message: s("message"), wait: typeof v?.retryAfterSeconds === "number" ? v.retryAfterSeconds : null } };
  }
  if (status >= 500) return "unavailable";
  if (v?.status === true) return { yes: v };
  if (v?.status === false) return { no: { kind: s("errorType"), message: s("message"), wait: null } };
  return "unavailable";
}

function waitSaid(secs: number): string {
  if (secs >= 60) {
    const m = Math.ceil(secs / 60);
    return m === 1 ? "Espera 1 minuto y vuelve a intentarlo." : `Espera ${m} minutos y vuelve a intentarlo.`;
  }
  return `Espera ${Math.max(secs, 1)} segundos y vuelve a intentarlo.`;
}

const OURS: Record<string, string> = {
  sesion_vencida: "Tu sesión de Capibara Traductor venció. Vuelve a entrar.",
  scan_no_habilitado: "Este scan está en la lista de espera de Capikoma.",
  sin_permiso: "No tienes permiso para gastar el saldo de ese scan en IA. Pídeselo al dueño del scan.",
  sin_saldo: "Ese scan no tiene saldo disponible.",
  codigo_invalido: "Ese código no sirve. Revísalo o pide otro.",
  demasiados_intentos: "Demasiados intentos.",
  no_autorizado: "Capibara Traductor no reconoce a este servidor. Avisa a Capikoma.",
  datos_invalidos: "Los datos no son válidos.",
};

/** As capibara.rs `reason`: Capibara's message as it comes, else ours; its wait said when the words have no number. */
export function reason(kind: string, message: string, wait: number | null): string {
  const said = message.trim() || OURS[kind] || "Capibara Traductor no aceptó la operación.";
  return wait != null && !/\d/.test(said) ? `${said} ${waitSaid(wait)}` : said;
}

/** A refusal as the app reads it: 429 kept, any other a 402. */
export function whoSays(status: number, kind: string, message: string, wait: number | null): Response {
  return Response.json({ error: reason(kind, message, wait) }, { status: status === 429 ? 429 : REFUSED });
}

export class Capibara {
  constructor(private root: string) {}

  setting(name: string): string | null {
    return setting(this.root, name);
  }

  /** As capibara.rs `call`: null when it isn't configured. */
  async call(get: boolean, path: string, sesion: string | null, ip: string | null, body: unknown): Promise<Said | null> {
    const url = this.setting("CAPIBARA_API_URL");
    const token = this.setting("CAPIKOMA_SERVICIO_TOKEN");
    if (!url || !token) return null;
    const headers: Record<string, string> = { authorization: `Bearer ${token}` };
    if (sesion) headers["x-capikoma-sesion"] = sesion;
    if (ip) headers["x-capikoma-ip"] = ip;
    if (body !== undefined) headers["content-type"] = "application/json";
    try {
      const r = await fetch(`${url.replace(/\/+$/, "")}${path}`, { method: get ? "GET" : "POST", headers, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(30_000) });
      let v: Record<string, unknown> | null = null;
      try {
        v = (await r.json()) as Record<string, unknown>;
      } catch {
        v = null;
      }
      return readAnswer(r.status, v);
    } catch (e) {
      console.warn(`capibara: ${path} unreachable: ${e}`);
      return "unavailable";
    }
  }
}

/** As mailcode.rs `email_of`: an email as typed, lowercased and checked, or null. */
export function emailOf(s: string): string | null {
  const e = s.trim().toLowerCase();
  const at = e.indexOf("@");
  if (at < 0) return null;
  const [user, host] = [e.slice(0, at), e.slice(at + 1)];
  const ok = user !== "" && host.includes(".") && !host.startsWith(".") && !host.endsWith(".") && e.length <= 254 && !/[\s\p{Cc}<>,;"]/u.test(e);
  return ok ? e : null;
}

/** As api.rs `client_ip`: Cloudflare's, else the last of the forwarded list, else x-real-ip. */
export function clientIp(req: Request): string {
  const get = (k: string) => req.headers.get(k)?.trim() || null;
  return get("cf-connecting-ip") ?? get("x-forwarded-for")?.split(",").pop()?.trim() ?? get("x-real-ip") ?? "local";
}

/** As appver.rs: an app older than 3.56.0 (one that doesn't say its version: 3.71.0) is told to update. */
export const UPDATE = "ya existe una versión nueva de Capikoma: descárgala en capichan.com/capikoma y vuelve a entrar";
export function tooOld(req: Request, min: [number, number, number] = [3, 56, 0]): boolean {
  const said = req.headers.get("x-capikoma-app");
  const m = said?.trim().replace(/^v/, "").split(/[-+]/)[0]?.split(".");
  const v: [number, number, number] = m && /^\d+$/.test(m[0] ?? "") ? [Number(m[0]), Number(m[1] ?? 0) || 0, Number(m[2] ?? 0) || 0] : [3, 71, 0];
  for (let i = 0; i < 3; i++) if (v[i] !== min[i]) return v[i]! < min[i]!;
  return false;
}
