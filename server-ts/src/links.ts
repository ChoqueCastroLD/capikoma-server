/**
 * Each account's Capibara session (capibara.rs Link), kept here: the only copy of its `sesion`, Capibara's name and
 * avatar, the scan the person is on, the last good answer about their scans. The Rust server reads them all at start and
 * sends them all back after each change (a sign-in, a sign-out, another scan chosen).
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { PrismaClient } from "./generated/prisma/client";

export type LinkJson = { sesion: string; capibara_id: number; username: string; avatar: string; scan: number | null; team: unknown };
/** By account id, as capibara.rs keeps them. */
export type LinksJson = Record<string, LinkJson>;

export class Links {
  constructor(private db: PrismaClient) {}

  async all(): Promise<LinksJson> {
    const rows = await this.db.capibaraLink.findMany({ orderBy: { userId: "asc" } });
    return Object.fromEntries(rows.map((r) => [String(r.userId), { sesion: r.sesion, capibara_id: r.capibaraId, username: r.username, avatar: r.avatar, scan: r.scan, team: r.team == null ? null : JSON.parse(r.team) }]));
  }

  /** All of them, in place of what was here, at once. */
  async put(links: LinksJson): Promise<void> {
    const d = this.db;
    await d.$transaction([
      d.capibaraLink.deleteMany(),
      ...Object.entries(links).map(([u, l]) =>
        d.capibaraLink.create({ data: { userId: Number(u), sesion: String(l.sesion), capibaraId: Number(l.capibara_id), username: String(l.username ?? ""), avatar: String(l.avatar ?? ""), scan: l.scan == null ? null : Number(l.scan), team: l.team == null ? null : JSON.stringify(l.team) } }),
      ),
    ]);
  }
}

/** `<state>/capibara_links.json` into the database once (counter `links`); the file stays as a backup. -> how many. */
export async function importLinksOnce(p: PrismaClient, dir: string): Promise<number | null> {
  if ((await p.counter.count({ where: { name: "links" } })) > 0) return null;
  const path = join(dir, "capibara_links.json");
  const links = existsSync(path) ? (JSON.parse(readFileSync(path, "utf8")) as LinksJson) : {};
  await new Links(p).put(links);
  await p.counter.create({ data: { name: "links", value: Object.keys(links).length } });
  return Object.keys(links).length;
}
