import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Accounts } from "../src/accounts";
import { app } from "../src/app";
import { db } from "../src/db";
import { Groups, type GroupsJson, importGroupsOnce } from "../src/groups";
import { migrate } from "../src/schema";

const dir = mkdtempSync(join(tmpdir(), "capikoma-grp-"));
const p = db(`file:${join(dir, "t.db")}`);
const groups = new Groups(p);

beforeAll(async () => {
  await migrate(p, "migrations");
  for (const [id, n] of [[7, "ana"], [8, "bea"]] as const) await p.user.create({ data: { id, capibaraId: id, username: n, created: 1n } });
});
afterAll(async () => {
  await p.$disconnect();
  rmSync(dir, { recursive: true, force: true });
});

const state: GroupsJson = {
  next: 4,
  groups: [{ id: 3, name: "Mi grupo", owner: 7, created: 5, members: [{ user: 7, usar: true, gastar: true, invitar: true }, { user: 8, usar: true, gastar: false, invitar: false }] }],
  here: { "7": -3, "9": 12 },
  own: [8],
  invites: [{ id: 2, group: 3, by: 7, token: "ABCD-EFGH-JKMN-PQRS", email: null, exp: 99 }],
  next_invite: 2,
};

test("the Groups' state goes in whole and comes back the same", async () => {
  expect(await groups.put(state)).toEqual([]);
  expect(await groups.all()).toEqual(state);
  // (again, changed: what was there is replaced, the counters never go back)
  const next = { ...state, groups: [{ ...state.groups[0]!, members: state.groups[0]!.members.slice(0, 1) }], invites: [], here: {}, own: [], next_invite: 3 };
  await groups.put(next);
  expect(await groups.all()).toEqual(next);
});

test("someone who isn't an account is left out, said", async () => {
  const odd = { ...state, groups: [...state.groups, { id: 5, name: "X", owner: 99, created: 1, members: [] }], next: 5 };
  odd.groups[0] = { ...odd.groups[0]!, members: [...odd.groups[0]!.members, { user: 42, usar: true, gastar: false, invitar: false }] };
  expect(await groups.put(odd)).toEqual(["grupo 5: su dueño 99 no es una cuenta", "grupo 3: 42 no es una cuenta"]);
  expect((await groups.all()).groups.map((g) => [g.id, g.members.length])).toEqual([[3, 2]]);
});

test("groups.json comes in once; the Rust server reads and writes through the internal routes", async () => {
  const d2 = mkdtempSync(join(tmpdir(), "capikoma-grp2-"));
  const q = db(`file:${join(d2, "t.db")}`);
  await migrate(q, "migrations");
  await q.user.create({ data: { id: 7, capibaraId: 7, username: "ana", created: 1n } });
  writeFileSync(join(d2, "groups.json"), JSON.stringify({ next: 1, groups: [{ id: 1, name: "G", owner: 7, created: 2, members: [{ user: 7, usar: true, gastar: true, invitar: true }] }], here: { "7": -1 }, own: [7] }));
  expect(await importGroupsOnce(q, d2)).toBe(1);
  expect(await importGroupsOnce(q, d2)).toBeNull();
  const s = app({ base: "http://127.0.0.1:9" }, new Accounts(q), new Groups(q), {} as never, {} as never, {} as never, {} as never, "k").listen(0);
  const at = `http://127.0.0.1:${s.server!.port}/internal/groups`;
  const h = { "x-capikoma-internal": "k", "content-type": "application/json" };
  const got = (await (await fetch(at, { headers: h })).json()) as GroupsJson;
  expect([got.next, got.groups[0]!.name, got.here["7"], got.own, got.next_invite]).toEqual([1, "G", -1, [7], 0]);
  const put = await fetch(at, { method: "PUT", headers: h, body: JSON.stringify({ ...got, own: [] }) });
  expect(await put.json()).toEqual({ left_out: [] });
  expect(((await (await fetch(at, { headers: h })).json()) as GroupsJson).own).toEqual([]);
  expect((await fetch(at, { method: "PUT", body: "{}" })).status).toBe(403);
  s.stop();
  await q.$disconnect();
  rmSync(d2, { recursive: true, force: true });
});
