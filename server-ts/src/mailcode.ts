/**
 * Signing in with just an email (mailcode.rs, moved here): a Capikoma code (XXXX-XXXX) mailed through SMTP to an email
 * that isn't a Capibara account's. SMTP from the settings (`CAPIKOMA_SMTP_HOST`, `_PORT` (587), `_USER`, `_PASS`,
 * `CAPIKOMA_MAIL_FROM`): port 465 is TLS from the start, any other upgrades with STARTTLS (required with a password).
 * The password is never logged nor said. A code lives 10 minutes; 5 attempts (codes asked, codes typed wrong) per email
 * and per address each 15 minutes. Codes live in memory: a restart asks for a new one.
 */
import { randomBytes, timingSafeEqual } from "node:crypto";
import nodemailer from "nodemailer";

export const CODE_MS = 10 * 60_000;
export const TRIES = 5;
export const WINDOW_MS = 15 * 60_000;
const ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789";
export const NO_SMTP = "Entrar solo con tu correo aún no está disponible en este servidor. Entra con tu cuenta de Capibara Traductor.";
export const TOO_MANY = "Demasiados intentos con este correo. Espera 15 minutos y vuelve a intentarlo.";
export const BAD_CODE = "Ese código no sirve. Revísalo o pide otro.";
export const OLD_CODE = "Ese código ya venció. Pide otro.";
export const NOT_SENT = "No se pudo mandar el correo. Intenta de nuevo en unos minutos.";

export type Smtp = { host: string; port: number; user: string; pass: string; from: string; name: string };

/** `CAPIKOMA_MAIL_FROM` as an address and a name: `a@b.com` or `Capikoma <a@b.com>` (the server rejected the whole
 * second form as the address, «Bad sender address syntax», and no code was mailed). */
export function fromOf(v: string): { address: string; name: string } {
  const m = /^\s*"?([^"<]*?)"?\s*<([^>]+)>\s*$/.exec(v);
  if (m) return { address: (m[2] ?? "").trim(), name: (m[1] ?? "").trim() || "Capikoma" };
  return { address: v.trim(), name: "Capikoma" };
}
export type No = "too-many" | "bad" | "old";
export const said: Record<No, string> = { "too-many": TOO_MANY, bad: BAD_CODE, old: OLD_CODE };

function newCode(): string {
  const s = [...randomBytes(8)].map((b) => ALPHABET[b % ALPHABET.length]).join("");
  return `${s.slice(0, 4)}-${s.slice(4)}`;
}
/** A code typed: its letters only, uppercased (with or without the dash). */
const letters = (s: string) => s.replace(/[^0-9a-z]/gi, "").toUpperCase();

export class MailCodes {
  private pending = new Map<string, { code: string; at: number }>();
  private tries = new Map<string, number[]>();

  constructor(private now: () => number = Date.now) {}

  /** One attempt for each key now: false when any had TRIES in the window. */
  private attempt(keys: string[]): boolean {
    const now = this.now();
    for (const k of keys) {
      const l = (this.tries.get(k) ?? []).filter((at) => now - at < WINDOW_MS);
      this.tries.set(k, l);
      if (l.length >= TRIES) return false;
    }
    for (const k of keys) this.tries.get(k)!.push(now);
    return true;
  }

  /** A new code for `email`, asked from `ip`; null: too many attempts. */
  codeFor(email: string, ip: string): string | null {
    if (!this.attempt([`e:${email}`, `i:${ip}`])) return null;
    const code = newCode();
    this.pending.set(email, { code, at: this.now() });
    return code;
  }

  /** The code waiting for `email` dropped: the account's code comes from Capibara now. */
  forget(email: string): void {
    this.pending.delete(email);
  }

  waiting(email: string): boolean {
    return this.pending.has(email);
  }

  /** The code typed for `email` from `ip`: null once (it's used up), else why not. A wrong one is an attempt. */
  check(email: string, ip: string, typed: string): No | null {
    const w = this.pending.get(email);
    if (!w) return "bad";
    if (this.now() - w.at >= CODE_MS) {
      this.pending.delete(email);
      return "old";
    }
    const [a, b] = [Buffer.from(letters(typed)), Buffer.from(letters(w.code))];
    if (a.length === b.length && timingSafeEqual(a, b)) {
      this.pending.delete(email);
      return null;
    }
    if (!this.attempt([`e:${email}`, `i:${ip}`])) {
      this.pending.delete(email);
      return "too-many";
    }
    return "bad";
  }
}

/** The mail with the code: subject and plain text as mailcode.rs `message`. */
export function message(code: string) {
  return { subject: `Tu código de Capikoma: ${code}`, text: `Tu código para entrar en Capikoma es:\r\n\r\n    ${code}\r\n\r\nVence en 10 minutos. Si no lo pediste, ignora este correo.\r\n` };
}

/** Sent through `smtp`; false (said in the log without the password) when it couldn't be. */
export async function send(smtp: Smtp, to: string, subject: string, text: string): Promise<boolean> {
  const t = nodemailer.createTransport({
    host: smtp.host,
    port: smtp.port,
    secure: smtp.port === 465,
    requireTLS: smtp.port !== 465 && smtp.pass !== "",
    auth: smtp.user || smtp.pass ? { user: smtp.user, pass: smtp.pass } : undefined,
    connectionTimeout: 20_000,
    greetingTimeout: 20_000,
    socketTimeout: 30_000,
  });
  try {
    await t.sendMail({ from: { name: smtp.name, address: smtp.from }, to, subject, text });
    return true;
  } catch (e) {
    console.warn(`mail code: ${String((e as Error).message ?? e).replaceAll(smtp.pass || "\u0000", "<redacted>")}`);
    return false;
  } finally {
    t.close();
  }
}

/** The SMTP in the settings (`CAPIKOMA_SMTP_*`, `CAPIKOMA_MAIL_FROM`), or null. */
export function smtpOf(c: { setting(name: string): string | null }): Smtp | null {
  const [host, from] = [c.setting("CAPIKOMA_SMTP_HOST"), c.setting("CAPIKOMA_MAIL_FROM")];
  if (!host || !from) return null;
  const port = Number(c.setting("CAPIKOMA_SMTP_PORT") ?? 587) || 587;
  const f = fromOf(from);
  return { host, port, user: c.setting("CAPIKOMA_SMTP_USER") ?? "", pass: c.setting("CAPIKOMA_SMTP_PASS") ?? "", from: f.address, name: f.name };
}
