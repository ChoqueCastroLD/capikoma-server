/**
 * The balances' ledger (credits.rs Grant), kept here: every top-up, operator's adjustment and one-time step, in order.
 * The Rust server reads it whole at start and adds to it through here, waiting for each one to be written.
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { PrismaClient } from "./generated/prisma/client";

/** As credits.rs's Grant. */
export type GrantJson = { at: number; wallet: string; usd: number; note: string; by: string; key?: string };

const json = (g: { at: bigint; wallet: string; usd: number; note: string; by: string; key: string }): GrantJson => {
  const j: GrantJson = { at: Number(g.at), wallet: g.wallet, usd: g.usd, note: g.note, by: g.by };
  if (g.key) j.key = g.key;
  return j;
};
const row = (g: GrantJson) => ({ at: BigInt(Math.trunc(g.at)), wallet: String(g.wallet), usd: Number(g.usd), note: String(g.note ?? ""), by: String(g.by ?? ""), key: String(g.key ?? "") });

export class Credits {
  constructor(private db: PrismaClient) {}

  async all(): Promise<GrantJson[]> {
    return (await this.db.grant.findMany({ orderBy: { id: "asc" } })).map(json);
  }

  async grant(g: GrantJson): Promise<GrantJson> {
    return json(await this.db.grant.create({ data: row(g) }));
  }

  /** Made once by its key, however many times it's asked. -> whether it was made now. */
  async grantOnce(g: GrantJson): Promise<boolean> {
    if (!g.key) {
      await this.grant(g);
      return true;
    }
    return this.db.$transaction(async (tx) => {
      if (await tx.grant.findFirst({ where: { key: g.key } })) return false;
      await tx.grant.create({ data: row(g) });
      return true;
    });
  }
}

/**
 * `<state>/credits.jsonl` into the database once (marked by the counter `credits`); after that the database is the
 * ledger, and the file stays as a backup. -> the lines brought in, or null (done before).
 */
export async function importCreditsOnce(p: PrismaClient, dir: string): Promise<number | null> {
  if ((await p.counter.count({ where: { name: "credits" } })) > 0) return null;
  const path = join(dir, "credits.jsonl");
  const lines = existsSync(path) ? readFileSync(path, "utf8").split("\n").filter((l) => l.trim()) : [];
  const grants = lines.flatMap((l) => {
    try {
      return [JSON.parse(l) as GrantJson];
    } catch {
      return [];
    }
  });
  await p.$transaction([...grants.map((g) => p.grant.create({ data: row(g) })), p.counter.create({ data: { name: "credits", value: grants.length } })]);
  return grants.length;
}
