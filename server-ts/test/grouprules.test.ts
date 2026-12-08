import { expect, test } from "bun:test";
import * as R from "../src/grouprules";
import type { GroupsJson } from "../src/groups";

// groups.rs's tests, on the rules moved here.
const empty = (): GroupsJson => ({ next: 0, groups: [], here: {}, own: [], invites: [], next_invite: 0 });
const err = (f: () => unknown) => {
  try {
    f();
  } catch (e) {
    return (e as Error).message;
  }
  return null;
};

test("a Group is a negative scan and its owner may do all", () => {
  const f = empty();
  const a = R.create(f, 7, "  Los   del  sótano ", 1);
  expect([a.id, a.name, R.scanId(a.id), R.groupOf(-1), R.groupOf(12)]).toEqual([1, "Los del sótano", -1, 1, null]);
  expect(a.members).toEqual([{ user: 7, usar: true, gastar: true, invitar: true }]);
  expect(f.here["7"]).toBe(-1);
});

test("three Groups owned at most, names checked", () => {
  const f = empty();
  for (const n of ["Uno", "Dos", "Tres"]) R.create(f, 7, n, 1);
  expect(err(() => R.create(f, 7, "Cuatro", 1))).toContain("3 grupos");
  expect(R.create(f, 8, "Cuatro", 1).id).toBe(4);
  for (const bad of [" ", "a", "x".repeat(61)]) expect(err(() => R.cleanName(bad))).not.toBeNull();
  expect(R.cleanName("ab\u0007c")).toBe("abc");
});

test("invitations live seven days and an email's is used once", () => {
  const f = empty();
  R.create(f, 7, "Uno", 1);
  const link = R.invite(f, 1, 7, null, 1000);
  expect(R.invite(f, 1, 7, null, 2000)).toEqual(link);
  expect(R.tokenIn(`https://x.test/capikoma/unirse/${link.token.toLowerCase()}/`)).toBe(link.token);
  expect(R.tokenIn(link.token.replaceAll("-", ""))).toBe(link.token);
  expect(err(() => R.join(f, 8, link.token, 1000 + R.INVITE_MS))).toContain("venció");
  expect(R.join(f, 8, link.token, 3000).id).toBe(1);
  expect(R.join(f, 9, link.token, 3000).id).toBe(1);
  expect(f.groups[0]!.members.find((m) => m.user === 8)).toEqual({ user: 8, usar: true, gastar: false, invitar: false });
  expect(err(() => R.invite(f, 1, 8, null, 3000))).toBe(R.NO_INVITE);
  const mail = R.invite(f, 1, 7, "x@y.z", 3000);
  expect(R.joinByEmail(f, 10, "x@y.z", 4000).length).toBe(1);
  expect(f.here["10"]).toBe(-1);
  expect(err(() => R.join(f, 11, mail.token, 4000))).not.toBeNull();
  expect(R.joinByEmail(f, 11, "x@y.z", 4000)).toEqual([]);
  for (let n = 0; n < R.MAX_EMAIL_INVITES; n++) R.invite(f, 1, 7, `p${n}@y.z`, 5000);
  expect(err(() => R.invite(f, 1, 7, "otro@y.z", 5000))).toContain("esperando");
  expect(R.invite(f, 1, 7, "p0@y.z", 5000).email).toBe("p0@y.z");
});

test("only the owner changes and removes, and the owner stays", () => {
  const f = empty();
  R.create(f, 7, "Uno", 1);
  const link = R.invite(f, 1, 7, null, 1);
  R.join(f, 8, link.token, 2);
  R.join(f, 9, link.token, 2);
  expect(err(() => R.setMember(f, 1, 8, 9, true, true, true))).toBe(R.ONLY_OWNER);
  expect(err(() => R.setMember(f, 1, 7, 7, false, false, false))).not.toBeNull();
  R.setMember(f, 1, 7, 8, true, true, true);
  expect(f.groups[0]!.members.find((m) => m.user === 8)!.gastar).toBe(true);
  expect(err(() => R.remove(f, 1, 8, 9))).toBe(R.ONLY_OWNER);
  expect(err(() => R.remove(f, 1, 7, 7))).not.toBeNull();
  R.remove(f, 1, 9, 9);
  expect(f.here["9"]).toBeUndefined();
  expect(err(() => R.view(f, 1, 9, 3))).toBe(R.NOT_IN);
  expect(new R.GroupError(R.NOT_IN).refused && !new R.GroupError("El dueño no puede salir de su grupo.").refused).toBe(true);
  R.remove(f, 1, 7, 8);
  expect(f.groups[0]!.members.length).toBe(1);
});
