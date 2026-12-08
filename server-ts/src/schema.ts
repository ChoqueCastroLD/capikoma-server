import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { PrismaClient } from "./generated/prisma/client";

/**
 * The database's tables, kept up with prisma/schema.prisma by the SQL files in `migrations/` (`NNNN_name.sql`, in order,
 * each once; `_migraciones` says which went in). A change of the schema is a new file:
 *   bunx prisma migrate diff --from-config-datasource --to-schema prisma/schema.prisma --script -o migrations/NNNN_x.sql
 * (then take out its DROP of `_migraciones`, the files' own record)
 * against a database at the last one (test/accounts.test.ts checks that the files make exactly the schema). Starting needs
 * no Prisma engine. A database made before the files (its tables there, no `_migraciones`) counts as at 0001.
 * -> the files that went in now.
 */
export async function migrate(p: PrismaClient, dir: string): Promise<string[]> {
  if (!existsSync(dir)) throw new Error(`no ${dir} to make the database with`);
  await p.$executeRawUnsafe('CREATE TABLE IF NOT EXISTS "_migraciones" ("name" TEXT NOT NULL PRIMARY KEY, "at" INTEGER NOT NULL)');
  const done = new Set((await p.$queryRawUnsafe<{ name: string }[]>('SELECT name FROM "_migraciones"')).map((r) => r.name));
  const files = readdirSync(dir).filter((f) => /^\d{4}_.+\.sql$/.test(f)).sort();
  if (!done.size && files[0]) {
    const old = await p.$queryRawUnsafe<{ name: string }[]>("SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'User'");
    if (old.length) {
      await p.$executeRawUnsafe('INSERT INTO "_migraciones" ("name", "at") VALUES (?, ?)', files[0], Date.now());
      done.add(files[0]);
    }
  }
  const now: string[] = [];
  for (const f of files.filter((f) => !done.has(f))) {
    const statements = readFileSync(join(dir, f), "utf8")
      .split("\n")
      .filter((l) => !l.trim().startsWith("--"))
      .join("\n")
      .split(";")
      .map((s) => s.trim())
      .filter(Boolean);
    await p.$transaction([...statements.map((s) => p.$executeRawUnsafe(s)), p.$executeRawUnsafe('INSERT INTO "_migraciones" ("name", "at") VALUES (?, ?)', f, Date.now())]);
    now.push(f);
  }
  return now;
}
