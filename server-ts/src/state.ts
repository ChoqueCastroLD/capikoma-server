/**
 * Small pieces of the Rust server's state kept whole by name (the State table): the PCs' tokens (`gpu-tokens`), the
 * emails known to be Capibara accounts (`capibara-emails`). Each is brought in once from its file in the state folder,
 * which then stays as a backup.
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { PrismaClient } from "./generated/prisma/client";

/** The names kept, and the file each comes from the first time. */
export const FILES: Record<string, string> = { "gpu-tokens": "gpu-tokens.json", "capibara-emails": "capibara_emails.json" };

export class State {
  constructor(private db: PrismaClient) {}

  /** `name`'s state, or null: none kept yet. */
  async get(name: string): Promise<unknown> {
    const r = await this.db.state.findUnique({ where: { name } });
    return r ? JSON.parse(r.json) : null;
  }

  async put(name: string, v: unknown): Promise<void> {
    const json = JSON.stringify(v);
    await this.db.state.upsert({ where: { name }, create: { name, json }, update: { json } });
  }
}

/** Each name with no state yet, from its file (an empty state when there's none). -> the names brought in now. */
export async function importStatesOnce(p: PrismaClient, dir: string): Promise<string[]> {
  const s = new State(p);
  const now: string[] = [];
  for (const [name, file] of Object.entries(FILES)) {
    if ((await s.get(name)) != null) continue;
    const path = join(dir, file);
    await s.put(name, existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : {});
    now.push(name);
  }
  return now;
}
