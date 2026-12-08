import { Accounts } from "./accounts";
import { app } from "./app";
import { Capibara } from "./capibara";
import { smtpOf } from "./mailcode";
import { db } from "./db";
import { Credits, importCreditsOnce } from "./credits";
import { Groups, importGroupsOnce } from "./groups";
import { importAccountsOnce } from "./import";
import { importLinksOnce, Links } from "./links";
import { migrate } from "./schema";
import { importStatesOnce, State } from "./state";
import { importTokensOnce, Tokens } from "./tokens";

/**
 * `CAPIKOMA_RUST_URL`: where the Rust server answers (default http://127.0.0.1:7878); `CAPIKOMA_TS_PORT`: this one's
 * port; `CAPIKOMA_ROOT`: the library (its `.capibara_service`); `CAPIKOMA_INTERNAL_KEY`: the key the Rust server asks with; `CAPIKOMA_STATE_DIR`: the Rust server's state folder,
 * whose accounts.json, groups.json, credits.jsonl, capibara_links.json and agent-tokens.json are brought in the first time (each once); `CAPIKOMA_TS_MIGRATIONS`: the database's SQL files (schema.ts).
 */
const base = process.env.CAPIKOMA_RUST_URL ?? "http://127.0.0.1:7878";
const port = Number(process.env.CAPIKOMA_TS_PORT ?? 7879);
const p = db();
const capibara = new Capibara(process.env.CAPIKOMA_ROOT ?? "/data");
for (const f of await migrate(p, process.env.CAPIKOMA_TS_MIGRATIONS ?? "migrations")) console.log(`base: ${f} aplicada`);
if (process.env.CAPIKOMA_STATE_DIR) {
  const n = await importAccountsOnce(p, process.env.CAPIKOMA_STATE_DIR);
  if (n) console.log(`accounts.json traído a la base: ${n.users} cuentas, ${n.sessions} sesiones`);
  const g = await importGroupsOnce(p, process.env.CAPIKOMA_STATE_DIR);
  if (g != null) console.log(`groups.json traído a la base: ${g} grupos`);
  const c = await importCreditsOnce(p, process.env.CAPIKOMA_STATE_DIR);
  if (c != null) console.log(`credits.jsonl traído a la base: ${c} movimientos`);
  const l = await importLinksOnce(p, process.env.CAPIKOMA_STATE_DIR);
  if (l != null) console.log(`capibara_links.json traído a la base: ${l} sesiones de Capibara`);
  const t = await importTokensOnce(p, process.env.CAPIKOMA_STATE_DIR);
  if (t != null) console.log(`agent-tokens.json traído a la base: ${t} tokens`);
  for (const n of await importStatesOnce(p, process.env.CAPIKOMA_STATE_DIR)) console.log(`${n} traído a la base`);
}
app({ base }, new Accounts(p), new Groups(p), new Credits(p), new Links(p), new Tokens(p), new State(p), process.env.CAPIKOMA_INTERNAL_KEY ?? "", {
  capibara,
  links: new Links(p),
  state: new State(p),
  groups: new Groups(p),
  smtp: () => smtpOf(capibara),
}).listen({ port, idleTimeout: 0 });
console.log(`capikoma-ts on :${port}, the rest to ${base}`);
// (started by a test's process: it goes when that one does)
const parent = Number(process.env.CAPIKOMA_TS_PARENT ?? 0);
if (parent) {
  setInterval(() => {
    try {
      process.kill(parent, 0);
    } catch {
      process.exit(0);
    }
  }, 1000);
}
