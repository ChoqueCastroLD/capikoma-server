/**
 * The Groups' rules (groups.rs, moved here), on the whole state as groups.ts keeps it: who may do what in a Group, its
 * invitations (the link, an email's), joining, leaving. Each function changes `f` in place and returns what the person
 * reads, or throws a GroupError with the words they read.
 */
import { randomBytes } from "node:crypto";
import type { GroupJson, GroupsJson, InviteJson } from "./groups";

/** The most Groups one person owns. */
export const MAX_OWNED = 3;
const NAME_MAX = 60;
/** How long an invitation lives. */
export const INVITE_MS = 7 * 24 * 3600 * 1000;
/** Invitations by email waiting at once in one Group. */
export const MAX_EMAIL_INVITES = 20;

export const NOT_IN = "Ya no estás en ese grupo.";
export const ONLY_OWNER = "Solo el dueño del grupo puede hacer eso.";
export const NO_INVITE = "No tienes permiso para invitar a este grupo.";

export class GroupError extends Error {
  /** A refusal (not in it, not allowed), not a mistake to fix. */
  get refused(): boolean {
    return [NOT_IN, ONLY_OWNER, NO_INVITE].includes(this.message);
  }
}

/** Group `g` as a scan's id (Capibara's are positive, a Group's negative). */
export const scanId = (g: number) => -g;
export const groupOf = (scan: number) => (scan < 0 ? -scan : null);

/** A Group's name as typed: trimmed, spaces folded, no control characters. */
export function cleanName(name: string): string {
  const n = [...name.split(/\s+/).filter(Boolean).join(" ")].filter((c) => !/\p{Cc}/u.test(c)).join("");
  const count = [...n].length;
  if (count === 0) throw new GroupError("Escribe el nombre del grupo.");
  if (count === 1) throw new GroupError("El nombre del grupo necesita al menos 2 letras.");
  if (count > NAME_MAX) throw new GroupError("El nombre del grupo puede tener hasta 60 letras.");
  return n;
}

const ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789";
function newToken(): string {
  const s = [...randomBytes(16)].map((b) => ALPHABET[b % ALPHABET.length]).join("");
  return `${s.slice(0, 4)}-${s.slice(4, 8)}-${s.slice(8, 12)}-${s.slice(12)}`;
}

/** The token in what was pasted: the whole link or the token, any case, with or without its dashes. */
export function tokenIn(pasted: string): string {
  const last = pasted.trim().replace(/\/+$/, "").split("/").pop() ?? "";
  const t = [...last].filter((c) => /[0-9a-z]/i.test(c)).join("").toUpperCase();
  return t.length === 16 ? `${t.slice(0, 4)}-${t.slice(4, 8)}-${t.slice(8, 12)}-${t.slice(12)}` : t;
}

function member(f: GroupsJson, id: number, by: number): GroupJson {
  const g = f.groups.find((g) => g.id === id && g.members.some((m) => m.user === by));
  if (!g) throw new GroupError(NOT_IN);
  return g;
}

function newInvite(f: GroupsJson, group: number, by: number, email: string | null, now: number): InviteJson {
  f.next_invite += 1;
  const inv = { id: f.next_invite, group, by, token: newToken(), email, exp: now + INVITE_MS };
  f.invites.push(inv);
  return inv;
}

/** A new Group, `owner` its owner with every permission, and on it now. */
export function create(f: GroupsJson, owner: number, name: string, now: number): GroupJson {
  const n = cleanName(name);
  if (f.groups.filter((g) => g.owner === owner).length >= MAX_OWNED) throw new GroupError(`Ya tienes ${MAX_OWNED} grupos, el máximo por cuenta.`);
  f.next = Math.max(f.next, ...f.groups.map((g) => g.id), 0) + 1;
  const g = { id: f.next, name: n, owner, created: now, members: [{ user: owner, usar: true, gastar: true, invitar: true }] };
  f.groups.push(g);
  f.here[String(owner)] = scanId(g.id);
  return g;
}

/** Group `id` as `by` sees it (a member), with its live invitations for those who may invite. */
export function view(f: GroupsJson, id: number, by: number, now: number): { group: GroupJson; invites: InviteJson[] } {
  const g = member(f, id, by);
  const may = g.members.some((m) => m.user === by && m.invitar);
  return { group: g, invites: may ? f.invites.filter((i) => i.group === id && i.exp > now) : [] };
}

/** An invitation by `by` (who may invite): one email's, or the Group's link (the live one if there is one). */
export function invite(f: GroupsJson, id: number, by: number, email: string | null, now: number): InviteJson {
  const g = member(f, id, by);
  if (!g.members.some((m) => m.user === by && m.invitar)) throw new GroupError(NO_INVITE);
  f.invites = f.invites.filter((i) => i.exp > now);
  if (email == null) return f.invites.find((i) => i.group === id && i.email == null) ?? newInvite(f, id, by, null, now);
  f.invites = f.invites.filter((i) => !(i.group === id && i.email === email));
  if (f.invites.filter((i) => i.group === id && i.email != null).length >= MAX_EMAIL_INVITES) {
    throw new GroupError(`Este grupo ya tiene ${MAX_EMAIL_INVITES} invitaciones por correo esperando. Quita alguna antes.`);
  }
  return newInvite(f, id, by, email, now);
}

/** An invitation taken back (by whoever may invite there). */
export function revoke(f: GroupsJson, id: number, by: number, inviteId: number): void {
  const g = member(f, id, by);
  if (!g.members.some((m) => m.user === by && m.invitar)) throw new GroupError(NO_INVITE);
  f.invites = f.invites.filter((i) => !(i.group === id && i.id === inviteId));
}

function add(f: GroupsJson, user: number, inv: InviteJson): GroupJson | null {
  const g = f.groups.find((g) => g.id === inv.group);
  if (!g) return null;
  // (a new member works in it; spending its balance and inviting are the owner's to give)
  if (!g.members.some((m) => m.user === user)) g.members.push({ user, usar: true, gastar: false, invitar: false });
  return g;
}

/** `user` joins with what they pasted, and is on that Group now. */
export function join(f: GroupsJson, user: number, pasted: string, now: number): GroupJson {
  const token = tokenIn(pasted);
  const inv = f.invites.find((i) => i.token === token && i.exp > now);
  if (!inv) throw new GroupError("Esa invitación no es válida o ya venció. Pide otra.");
  const g = add(f, user, inv);
  if (!g) throw new GroupError("Ese grupo ya no existe.");
  if (inv.email != null) f.invites = f.invites.filter((i) => i.id !== inv.id);
  f.here[String(user)] = scanId(g.id);
  return g;
}

/** Signed in with `email`: the invitations sent to it, taken. -> the Groups joined. */
export function joinByEmail(f: GroupsJson, user: number, email: string, now: number): GroupJson[] {
  const mine = f.invites.filter((i) => i.exp > now && i.email === email);
  const joined = mine.map((i) => add(f, user, i)).filter((g): g is GroupJson => g != null);
  if (!mine.length) return joined;
  f.invites = f.invites.filter((i) => !mine.some((m) => m.id === i.id));
  if (joined[0] && !(String(user) in f.here)) f.here[String(user)] = scanId(joined[0].id);
  return joined;
}

/** An account made with a Capikoma code: it stands by its Groups. */
export function markOwn(f: GroupsJson, user: number): void {
  if (!f.own.includes(user)) f.own.push(user);
}

/** What `user` may do in Group `id`, set by its owner `by`. */
export function setMember(f: GroupsJson, id: number, by: number, user: number, usar: boolean, gastar: boolean, invitar: boolean): void {
  const g = member(f, id, by);
  if (g.owner !== by) throw new GroupError(ONLY_OWNER);
  if (user === g.owner) throw new GroupError("El dueño siempre puede hacerlo todo en su grupo.");
  const m = g.members.find((m) => m.user === user);
  if (!m) throw new GroupError("Esa persona ya no está en el grupo.");
  Object.assign(m, { usar, gastar, invitar });
}

/** `user` out of Group `id`: removed by its owner `by`, or leaving (`by` === `user`). The owner doesn't leave. */
export function remove(f: GroupsJson, id: number, by: number, user: number): void {
  const g = member(f, id, by);
  if (user === g.owner) throw new GroupError("El dueño no puede salir de su grupo.");
  if (by !== user && g.owner !== by) throw new GroupError(ONLY_OWNER);
  const before = g.members.length;
  g.members = g.members.filter((m) => m.user !== user);
  if (g.members.length === before) throw new GroupError("Esa persona ya no está en el grupo.");
  if (f.here[String(user)] === scanId(id)) delete f.here[String(user)];
}
