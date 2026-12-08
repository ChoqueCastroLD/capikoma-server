/**
 * Groups (groups.rs), kept here: the Groups with their members, the invitations, where each Capikoma account is, which
 * accounts stand by their Groups alone, the last ids given. The rules are still the Rust server's: it reads them all at
 * start and sends them all back after each change (a few rows: the state as a whole, so nothing gets out of order).
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { PrismaClient } from "./generated/prisma/client";

export type MemberJson = { user: number; usar: boolean; gastar: boolean; invitar: boolean };
export type GroupJson = { id: number; name: string; owner: number; created: number; members: MemberJson[] };
export type InviteJson = { id: number; group: number; by: number; token: string; email: string | null; exp: number };
/** As groups.rs's `File`. */
export type GroupsJson = { next: number; groups: GroupJson[]; here: Record<string, number>; own: number[]; invites: InviteJson[]; next_invite: number };

export class Groups {
  constructor(private db: PrismaClient) {}

  async all(): Promise<GroupsJson> {
    const [groups, invites, here, own, counters] = await Promise.all([
      this.db.group.findMany({ include: { members: true }, orderBy: { id: "asc" } }),
      this.db.invite.findMany({ orderBy: { id: "asc" } }),
      this.db.groupHere.findMany(),
      this.db.groupOwn.findMany({ orderBy: { userId: "asc" } }),
      this.db.counter.findMany(),
    ]);
    const counter = (n: string) => counters.find((c) => c.name === n)?.value ?? 0;
    return {
      next: counter("group"),
      groups: groups.map((g) => ({ id: g.id, name: g.name, owner: g.ownerId, created: Number(g.created), members: g.members.map((m) => ({ user: m.userId, usar: m.usar, gastar: m.gastar, invitar: m.invitar })) })),
      here: Object.fromEntries(here.map((h) => [String(h.userId), h.scan])),
      own: own.map((o) => o.userId),
      invites: invites.map((i) => ({ id: i.id, group: i.groupId, by: i.by, token: i.token, email: i.email, exp: Number(i.exp) })),
      next_invite: counter("invite"),
    };
  }

  /**
   * The whole state as the Rust server has it now, in place of what was here, at once. Members and owners that aren't
   * accounts here are left out (said): the database ties them to an account. -> what was left out.
   */
  async put(s: GroupsJson): Promise<string[]> {
    const users = new Set((await this.db.user.findMany({ select: { id: true } })).map((u) => u.id));
    const out: string[] = [];
    const groups = s.groups.filter((g) => users.has(g.owner) || (out.push(`grupo ${g.id}: su dueño ${g.owner} no es una cuenta`), false));
    const ids = new Set(groups.map((g) => g.id));
    const d = this.db;
    await d.$transaction([
      d.member.deleteMany(),
      d.invite.deleteMany(),
      d.group.deleteMany(),
      d.groupHere.deleteMany(),
      d.groupOwn.deleteMany(),
      d.counter.deleteMany({ where: { name: { in: ["group", "invite"] } } }),
      ...groups.map((g) =>
        d.group.create({
          data: {
            id: g.id,
            name: g.name,
            ownerId: g.owner,
            created: BigInt(g.created),
            members: { create: g.members.filter((m) => users.has(m.user) || (out.push(`grupo ${g.id}: ${m.user} no es una cuenta`), false)).map((m) => ({ userId: m.user, usar: m.usar, gastar: m.gastar, invitar: m.invitar })) },
          },
        }),
      ),
      ...s.invites.filter((i) => ids.has(i.group)).map((i) => d.invite.create({ data: { id: i.id, groupId: i.group, by: i.by, token: i.token, email: i.email, exp: BigInt(i.exp) } })),
      ...Object.entries(s.here).map(([u, scan]) => d.groupHere.create({ data: { userId: Number(u), scan } })),
      ...s.own.map((u) => d.groupOwn.create({ data: { userId: u } })),
      d.counter.create({ data: { name: "group", value: s.next } }),
      d.counter.create({ data: { name: "invite", value: s.next_invite } }),
    ]);
    return out;
  }
}

/**
 * `<state>/groups.json` into a database that has no Groups state yet (no counters: never written), once; after that the
 * database holds them, and the file stays as a backup. -> how many Groups came in, or null (nothing to do).
 */
export async function importGroupsOnce(p: PrismaClient, dir: string): Promise<number | null> {
  if ((await p.counter.count({ where: { name: "group" } })) > 0) return null;
  const path = join(dir, "groups.json");
  const f = existsSync(path) ? (JSON.parse(readFileSync(path, "utf8")) as Partial<GroupsJson>) : {};
  const s: GroupsJson = { next: f.next ?? 0, groups: f.groups ?? [], here: f.here ?? {}, own: f.own ?? [], invites: (f.invites ?? []).map((i) => ({ ...i, email: i.email ?? null })), next_invite: f.next_invite ?? 0 };
  const out = await new Groups(p).put(s);
  for (const o of out) console.warn(`groups.json: ${o}`);
  return s.groups.length;
}
