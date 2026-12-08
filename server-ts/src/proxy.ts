/**
 * Bun in front of the Rust server (checklist-velocidad §4): every route not yet in TypeScript goes to Rust as it came —
 * method, path and query, headers (cookies included), body — and its answer comes back as Rust gave it, streamed (the
 * app's event stream, exports and PSDs are never whole in memory here). Routes move to TypeScript one group at a time.
 */

/** Headers that belong to one hop, never passed on (RFC 9110 §7.6.1). */
const HOP = new Set(["connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade", "host"]);

export type Upstream = { base: string };

/** The request to Rust: same method, path, query, headers and body; where it came from in `x-forwarded-*`. */
export function toUpstream(req: Request, up: Upstream, client: string | null): Request {
  const url = new URL(req.url);
  const target = new URL(url.pathname + url.search, up.base);
  const headers = new Headers();
  for (const [k, v] of req.headers) {
    if (!HOP.has(k.toLowerCase())) headers.append(k, v);
  }
  // (what the proxy in front already said is kept as it is: Rust reads https from it for its cookies, and the person's
  // address as the list's last; this server only says what nobody said, as when it's reached directly)
  if (!headers.has("x-forwarded-host")) headers.set("x-forwarded-host", url.host);
  if (!headers.has("x-forwarded-proto")) headers.set("x-forwarded-proto", url.protocol.replace(":", ""));
  if (client && !headers.has("x-forwarded-for")) headers.set("x-forwarded-for", client);
  const hasBody = req.method !== "GET" && req.method !== "HEAD";
  // (a new connection each time: one kept from before may have been closed by Rust while idle, and a request sent on it
  // failed now and then, «no se pudo conectar»; on this machine a connection costs nothing)
  return new Request(target.toString(), { method: req.method, headers, body: hasBody ? req.body : undefined, redirect: "manual", duplex: "half", keepalive: false } as RequestInit);
}

/** The event streams open now (one per app open): said in the log every 5 minutes, to see one never closed. */
let streams = 0;
export const openStreams = () => streams;
setInterval(() => {
  if (streams > 0) console.log(`proxy: ${streams} event streams open`);
}, 300_000).unref?.();

/** The newest event streams a session may hold: an app whose network drops opens a new one each time, and the old one
 * stayed open behind Cloudflare for as long as it took to notice (117 of one person's in 20 minutes). */
export const STREAMS_PER_SESSION = 3;
const bySession = new Map<string, (() => void)[]>();

/** The session a request comes with (its cookie), to hold its event streams to a few. */
export function sessionOf(req: Request): string | null {
  const m = /(?:^|;\s*)vs_session=([^;]+)/.exec(req.headers.get("cookie") ?? "");
  return m?.[1] ?? null;
}

/** Rust's answer as it is: status, headers (every `set-cookie` kept apart), body streamed. `session`: whose it is. */
export function fromUpstream(res: Response, session: string | null = null): Response {
  const headers = new Headers();
  for (const [k, v] of res.headers) {
    if (!HOP.has(k.toLowerCase()) && k.toLowerCase() !== "set-cookie") headers.append(k, v);
  }
  for (const c of res.headers.getSetCookie()) headers.append("set-cookie", c);
  // (an event stream opens at once: Bun holds the headers until the first bytes, and Rust's first may be a keep-alive
  // 15 s away; an SSE comment goes first, which the app skips)
  if (res.body && (res.headers.get("content-type") ?? "").startsWith("text/event-stream")) {
    const up = res.body;
    let counted = true;
    streams++;
    let close = () => {};
    const done = () => {
      if (counted) streams--;
      counted = false;
      if (session) {
        const left = (bySession.get(session) ?? []).filter((x) => x !== close);
        if (left.length) bySession.set(session, left);
        else bySession.delete(session);
      }
    };
    const body = new ReadableStream<Uint8Array>({
      async start(c) {
        const r = up.getReader();
        // (the oldest of the session's beyond the newest few closed: Rust's end let go, the app's ended)
        close = () => {
          r.cancel("replaced").catch(() => {});
        };
        if (session) {
          const mine = [...(bySession.get(session) ?? []), close];
          bySession.set(session, mine);
          while (mine.length > STREAMS_PER_SESSION) mine.shift()!();
        }
        c.enqueue(new TextEncoder().encode(":\n\n"));
        try {
          for (;;) {
            const { done, value } = await r.read();
            if (done) break;
            c.enqueue(value);
          }
          c.close();
        } catch (e) {
          try {
            c.error(e);
          } catch {}
        } finally {
          done();
        }
      },
      cancel() {
        done();
        close();
      },
    });
    return new Response(body, { status: res.status, statusText: res.statusText, headers });
  }
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

/** One request through to Rust. Rust down: a 502 the app reads as «el servidor no responde». */
export async function pass(req: Request, up: Upstream, client: string | null): Promise<Response> {
  // (the body as Rust compressed it: unpacked here, it went on still saying `content-encoding: gzip`, and the app failed
  // to unpack the page's PSD, «no se pudo abrir la página»)
  // (`signal`: the person gone, what was asked of Rust for them is closed too)
  const ask = () => fetch(toUpstream(req, up, client), { decompress: false, signal: req.signal } as RequestInit);
  try {
    try {
      return fromUpstream(await ask(), sessionOf(req));
    } catch (e) {
      // (a read is asked once more: nothing it sends can be lost)
      if (req.method !== "GET" && req.method !== "HEAD") throw e;
      return fromUpstream(await ask(), sessionOf(req));
    }
  } catch (e) {
    // (said with its path, never its query: it may name a work)
    console.error(`proxy: ${req.method} ${new URL(req.url).pathname} failed: ${(e as Error).message ?? e}`);
    return Response.json({ error: "El servidor no responde. Intenta de nuevo en un momento." }, { status: 502 });
  }
}
