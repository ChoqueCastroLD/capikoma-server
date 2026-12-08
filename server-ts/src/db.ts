import { PrismaLibSql } from "@prisma/adapter-libsql";
import { PrismaClient } from "./generated/prisma/client";

/** The server's database (`CAPIKOMA_TS_DB`, a SQLite file). */
export function db(url = process.env.CAPIKOMA_TS_DB ?? "file:./capikoma.db") {
  return new PrismaClient({ adapter: new PrismaLibSql({ url }) });
}
