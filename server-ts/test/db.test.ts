import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { db } from "../src/db";

const dir = mkdtempSync(join(tmpdir(), "capikoma-ts-"));
const url = `file:${join(dir, "t.db")}`;
afterAll(() => rmSync(dir, { recursive: true, force: true }));

test("a person, their Group and its member, as the Rust server keeps them", async () => {
  const push = Bun.spawnSync(["bunx", "prisma", "db", "push"], { env: { ...process.env, CAPIKOMA_TS_DB: url }, stdout: "pipe", stderr: "pipe" });
  expect(push.exitCode).toBe(0);
  const p = db(url);
  await p.user.create({ data: { id: 7, capibaraId: 123, username: "ana", created: 1n } });
  await p.user.create({ data: { id: 8, username: "bea", email: "bea@correo.test", created: 2n } });
  await p.group.create({ data: { id: 3, name: "Mi grupo", ownerId: 7, created: 3n, members: { create: [{ userId: 7, usar: true, gastar: true, invitar: true }, { userId: 8, usar: true }] } } });
  const g = await p.group.findUniqueOrThrow({ where: { id: 3 }, include: { members: { orderBy: { userId: "asc" } } } });
  expect(g.members.map((m) => [m.userId, m.usar, m.gastar, m.invitar])).toEqual([
    [7, true, true, true],
    [8, true, false, false],
  ]);
  // (an email signs in one account)
  await expect(Promise.resolve(p.user.create({ data: { id: 9, username: "x", email: "bea@correo.test", created: 4n } }))).rejects.toThrow();
  await p.$disconnect();
});
