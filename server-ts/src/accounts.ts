/**
 * Accounts and sessions, owned here (checklist-velocidad §4): what the Rust server's accounts.rs kept in accounts.json,
 * now in the database, with the same rules. The Rust server asks for them through the internal routes (internal.ts) and
 * keeps a copy to read from; every change goes through here.
 */
import { createHash, randomBytes } from "node:crypto";
import type { PrismaClient, User } from "./generated/prisma/client";

export const SESSION_DAYS = 30;
const DAY_MS = 86_400_000;

export const sha256Hex = (s: string) => createHash("sha256").update(s).digest("hex");
export const randomToken = () => randomBytes(32).toString("hex");
/** Without control characters, at most 60. */
const clean = (s: string) => [...s].filter((c) => !/\p{Cc}/u.test(c)).slice(0, 60).join("");

/** A person as the Rust server reads it (accounts.rs User, its JSON names). */
export type UserJson = {
  id: number;
  capibara_id: number;
  username: string;
  slug: string | null;
  image_url: string | null;
  photo?: number;
  email: string | null;
  created: number;
  last_seen: number;
};

export function userJson(u: User): UserJson {
  const j: UserJson = { id: u.id, capibara_id: u.capibaraId, username: u.username, slug: u.slug, image_url: u.imageUrl, email: u.email, created: Number(u.created), last_seen: Number(u.lastSeen) };
  if (u.photo != null) j.photo = Number(u.photo);
  return j;
}

export class AccountError extends Error {}

export class Accounts {
  constructor(private db: PrismaClient, private now: () => number = Date.now) {}

  private async newSession(userId: number): Promise<string> {
    const now = this.now();
    const token = randomToken();
    await this.db.session.deleteMany({ where: { exp: { lte: BigInt(now) } } });
    await this.db.session.create({ data: { hash: sha256Hex(token), userId, exp: BigInt(now + SESSION_DAYS * DAY_MS) } });
    return token;
  }

  /** Signed in on Capibara: that account's row (made the first time, with Capibara's name and avatar), a new session. */
  async signIn(capibaraId: number, username: string, avatar: string): Promise<{ user: UserJson; token: string }> {
    if (!capibaraId) throw new AccountError("no account");
    const now = BigInt(this.now());
    const user = await this.db.$transaction(async (tx) => {
      const found = await tx.user.findFirst({ where: { capibaraId } });
      if (found) return tx.user.update({ where: { id: found.id }, data: { lastSeen: now } });
      const top = await tx.user.aggregate({ _max: { id: true } });
      return tx.user.create({ data: { id: (top._max.id ?? 0) + 1, capibaraId, username: clean(username), imageUrl: avatar.startsWith("https://") ? avatar : null, created: now, lastSeen: now } });
    });
    return { user: userJson(user), token: await this.newSession(user.id) };
  }

  /** Signed in with a Capikoma code to `email` (lowercased and checked before): its row (named by the email's first part). */
  async signInEmail(email: string): Promise<{ user: UserJson; token: string }> {
    if (!email.includes("@")) throw new AccountError("no email");
    const now = BigInt(this.now());
    const user = await this.db.$transaction(async (tx) => {
      const found = await tx.user.findFirst({ where: { capibaraId: 0, email } });
      if (found) return tx.user.update({ where: { id: found.id }, data: { lastSeen: now } });
      const top = await tx.user.aggregate({ _max: { id: true } });
      return tx.user.create({ data: { id: (top._max.id ?? 0) + 1, capibaraId: 0, username: clean(email.split("@")[0] ?? ""), email, created: now, lastSeen: now } });
    });
    return { user: userJson(user), token: await this.newSession(user.id) };
  }

  /** The account of a session token, while it lasts. */
  async byToken(token: string): Promise<UserJson | null> {
    const s = await this.db.session.findUnique({ where: { hash: sha256Hex(token) }, include: { user: true } });
    return s && Number(s.exp) > this.now() ? userJson(s.user) : null;
  }

  async signOut(token: string): Promise<void> {
    await this.db.session.deleteMany({ where: { hash: sha256Hex(token) } });
  }

  /** Every session of account `id` ends; -> how many there were. */
  async signOutAll(id: number): Promise<number> {
    return (await this.db.session.deleteMany({ where: { userId: id } })).count;
  }

  /** The name the studio sees (at most 60 characters, not empty). */
  async setName(id: number, name: string): Promise<UserJson> {
    const n = clean(name.trim());
    if (!n) throw new AccountError("el nombre no puede quedar vacío");
    const u = await this.db.user.findUnique({ where: { id } });
    if (!u) throw new AccountError("no such account");
    return userJson(await this.db.user.update({ where: { id }, data: { username: n } }));
  }

  /** The uploaded picture there (its version), or gone with the provider's too (null: the initials). */
  async setPhoto(id: number, version: number | null): Promise<UserJson> {
    const u = await this.db.user.findUnique({ where: { id } });
    if (!u) throw new AccountError("no such account");
    const data = version == null ? { photo: null, imageUrl: null } : { photo: BigInt(version) };
    return userJson(await this.db.user.update({ where: { id }, data }));
  }

  /** Everyone and every live session (only the tokens' hashes): what the Rust server's copy starts from. */
  async all(): Promise<{ users: UserJson[]; sessions: { hash: string; user: number; exp: number }[] }> {
    const users = await this.db.user.findMany({ orderBy: { lastSeen: "desc" } });
    const sessions = await this.db.session.findMany({ where: { exp: { gt: BigInt(this.now()) } } });
    return { users: users.map(userJson), sessions: sessions.map((s) => ({ hash: s.hash, user: s.userId, exp: Number(s.exp) })) };
  }
}
