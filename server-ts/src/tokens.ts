/**
 * Outside agents' API tokens (agentapi.rs Token), kept here, each whole (only its secret's hash, never the secret). The
 * Rust server reads them all at start and when an unknown token comes (made by the other server of a deploy), and sends
 * them all back after a change (made, renamed, revoked; its calls at most once a minute).
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { PrismaClient } from "./generated/prisma/client";

type TokenJson = Record<string, unknown> & { id: string; name: string; hash: string };
const n = (v: unknown) => Number(v ?? 0);

export class Tokens {
  constructor(private db: PrismaClient) {}

  async all(): Promise<TokenJson[]> {
    const rows = await this.db.agentToken.findMany({ orderBy: { created: "asc" } });
    return rows.map((r) => (r.data ? (JSON.parse(r.data) as TokenJson) : { id: r.id, name: r.name, hash: r.hash, projects: JSON.parse(r.projects), new_works: r.newWorks, perms: JSON.parse(r.perms), by: r.by, user: r.userId, created: Number(r.created), used: Number(r.used), calls: r.calls, expires: Number(r.expires), revoked: Number(r.revoked) }));
  }

  /** All of them, in place of what was here, at once. A person who isn't an account here: the token stays, unbound. */
  async put(list: TokenJson[]): Promise<void> {
    const users = new Set((await this.db.user.findMany({ select: { id: true } })).map((u) => u.id));
    const d = this.db;
    await d.$transaction([
      d.agentToken.deleteMany(),
      ...list.map((t) =>
        d.agentToken.create({
          data: {
            id: String(t.id),
            name: String(t.name),
            hash: String(t.hash),
            projects: JSON.stringify(t.projects ?? []),
            newWorks: !!t.new_works,
            perms: JSON.stringify(t.perms ?? []),
            by: String(t.by ?? ""),
            userId: t.user != null && users.has(n(t.user)) ? n(t.user) : null,
            created: BigInt(n(t.created)),
            used: BigInt(n(t.used)),
            calls: n(t.calls),
            expires: BigInt(n(t.expires)),
            revoked: BigInt(n(t.revoked)),
            data: JSON.stringify(t),
          },
        }),
      ),
    ]);
  }
}

/** `<state>/agent-tokens.json` into the database once (counter `tokens`); the file stays as a backup. -> how many. */
export async function importTokensOnce(p: PrismaClient, dir: string): Promise<number | null> {
  if ((await p.counter.count({ where: { name: "tokens" } })) > 0) return null;
  const path = join(dir, "agent-tokens.json");
  const list = existsSync(path) ? (JSON.parse(readFileSync(path, "utf8")) as TokenJson[]) : [];
  await new Tokens(p).put(list);
  await p.counter.create({ data: { name: "tokens", value: list.length } });
  return list.length;
}
