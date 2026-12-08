/**
 * What the Rust server asks of this one (it doesn't own them any more): accounts and sessions, the Groups' state, the balances' ledger, the Capibara sessions, the agents' tokens, the small pieces kept whole (state.ts). Only from this machine and
 * with the key both are started with (`CAPIKOMA_INTERNAL_KEY`); never passed on to Rust.
 */
import { Elysia } from "elysia";
import { AccountError, type Accounts } from "./accounts";
import type { Credits, GrantJson } from "./credits";
import type { Groups, GroupsJson } from "./groups";
import type { Links, LinksJson } from "./links";
import { FILES, type State } from "./state";
import type { Tokens } from "./tokens";

type Body = Record<string, unknown>;
const num = (v: unknown) => Number(v ?? 0);
const str = (v: unknown) => String(v ?? "");

export function internal(accounts: Accounts, groups: Groups, credits: Credits, links: Links, tokens: Tokens, state: State, key: string) {
  return new Elysia({ prefix: "/internal" })
    .onBeforeHandle(({ request, server, set }) => {
      const ip = server?.requestIP(request)?.address ?? "";
      const local = ip === "127.0.0.1" || ip === "::1" || ip === "::ffff:127.0.0.1";
      if (!key || !local || request.headers.get("x-capikoma-internal") !== key) {
        set.status = 403;
        return { error: "solo para el servidor" };
      }
    })
    .onError(({ error, set }) => {
      if (error instanceof AccountError) {
        set.status = 400;
        return { error: error.message };
      }
    })
    .get("/accounts", () => accounts.all())
    .post("/accounts/sign-in", ({ body }) => {
      const b = body as Body;
      return accounts.signIn(num(b.capibara_id), str(b.username), str(b.avatar));
    })
    .post("/accounts/sign-in-email", ({ body }) => accounts.signInEmail(str((body as Body).email)))
    .post("/accounts/sign-out", async ({ body }) => {
      await accounts.signOut(str((body as Body).token));
      return { ok: true };
    })
    .post("/accounts/sign-out-all", async ({ body }) => ({ gone: await accounts.signOutAll(num((body as Body).id)) }))
    .post("/accounts/photo", ({ body }) => {
      const b = body as Body;
      return accounts.setPhoto(num(b.id), b.version == null ? null : num(b.version));
    })
    .get("/groups", () => groups.all())
    .put("/groups", async ({ body }) => ({ left_out: await groups.put(body as GroupsJson) }))
    .get("/credits", () => credits.all())
    .post("/credits/grant", ({ body }) => credits.grant(body as GrantJson))
    .post("/credits/grant-once", async ({ body }) => ({ made: await credits.grantOnce(body as GrantJson) }))
    .get("/links", () => links.all())
    .put("/links", async ({ body }) => {
      await links.put(body as LinksJson);
      return { ok: true };
    })
    .get("/tokens", () => tokens.all())
    .put("/tokens", async ({ body }) => {
      await tokens.put(body as Parameters<Tokens["put"]>[0]);
      return { ok: true };
    })
    .get("/state/:name", async ({ params, set }) => {
      if (!(params.name in FILES)) {
        set.status = 404;
        return { error: "no such state" };
      }
      return (await state.get(params.name)) ?? {};
    })
    .put("/state/:name", async ({ params, body, set }) => {
      if (!(params.name in FILES)) {
        set.status = 404;
        return { error: "no such state" };
      }
      await state.put(params.name, body);
      return { ok: true };
    });
}
