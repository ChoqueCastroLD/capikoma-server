import { Elysia } from "elysia";
import type { Accounts } from "./accounts";
import type { Credits } from "./credits";
import type { Groups } from "./groups";
import type { Links } from "./links";
import type { State } from "./state";
import type { Tokens } from "./tokens";
import { internal } from "./internal";
import { pass, type Upstream } from "./proxy";
import { groupsRoutes } from "./groupsroutes";
import { routes, type WayIn } from "./routes";

/** What TypeScript answers itself (its health, the routes moved here (routes.ts), the Rust server's questions about accounts, Groups, balances, Capibara sessions and agents' tokens), and the rest passed to Rust. */
export function app(up: Upstream, accounts: Accounts, groups: Groups, credits: Credits, links: Links, tokens: Tokens, state: State, key: string, way: WayIn | null = null) {
  return new Elysia()
    .use(internal(accounts, groups, credits, links, tokens, state, key))
    .use(routes(up, accounts, key, way))
    .use(way?.groups ? groupsRoutes(up, accounts, key, { groups: way.groups, links: way.links, smtp: way.smtp ?? (() => null), sent: way.sent }) : new Elysia())
    .get("/capikoma/api/ts/health", () => ({ ok: true, server: "ts", upstream: up.base }))
    .all("*", ({ request, server }) => pass(request, up, server?.requestIP(request)?.address ?? null));
}
