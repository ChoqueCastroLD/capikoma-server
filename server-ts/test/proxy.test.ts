import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { app } from "../src/app";

// A stand-in for the Rust server, in this process: it says what it got, sets two cookies, streams an event stream.
let rust: ReturnType<typeof Bun.serve>;
let front: { stop: () => void; port: number };

beforeAll(() => {
  rust = Bun.serve({
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      if (url.pathname === "/capikoma/api/events") {
        const enc = new TextEncoder();
        const body = new ReadableStream({
          async start(c) {
            for (const n of [1, 2, 3]) {
              c.enqueue(enc.encode(`data: ${n}\n\n`));
              await Bun.sleep(20);
            }
            c.close();
          },
        });
        return new Response(body, { headers: { "content-type": "text/event-stream" } });
      }
      if (url.pathname === "/capikoma/api/kit") {
        // (Rust's compression layer: a PSD sent gzipped)
        return new Response(Bun.gzipSync(new TextEncoder().encode("8BPS".repeat(1000))), { headers: { "content-type": "application/octet-stream", "content-encoding": "gzip" } });
      }
      const headers = new Headers({ "content-type": "application/json" });
      headers.append("set-cookie", "vs_session=abc; Path=/; HttpOnly");
      headers.append("set-cookie", "other=1; Path=/");
      return new Response(
        JSON.stringify({ method: req.method, path: url.pathname, query: url.search, cookie: req.headers.get("cookie"), fwd: req.headers.get("x-forwarded-for"), proto: req.headers.get("x-forwarded-proto"), body: await req.text() }),
        { status: url.pathname.endsWith("/missing") ? 404 : 200, headers },
      );
    },
  });
  const a = app({ base: `http://127.0.0.1:${rust.port}` }, {} as never, {} as never, {} as never, {} as never, {} as never, {} as never, "").listen(0);
  front = { stop: () => a.stop(), port: a.server!.port! };
});

afterAll(() => {
  front.stop();
  rust.stop();
});

const at = (p: string) => `http://127.0.0.1:${front.port}${p}`;

describe("Bun in front of Rust", () => {
  test("what Rust doesn't have moved stays Rust's: method, path, query, cookie and body as they came", async () => {
    const r = await fetch(at("/capikoma/api/project?p=w&ch=c1"), { method: "PUT", headers: { cookie: "vs_session=xyz", "content-type": "application/json" }, body: '{"a":1}' });
    expect(r.status).toBe(200);
    const v = (await r.json()) as { fwd: string };
    expect(v).toMatchObject({ method: "PUT", path: "/capikoma/api/project", query: "?p=w&ch=c1", cookie: "vs_session=xyz", body: '{"a":1}' });
    expect(v.fwd).toContain("127.0.0.1");
  });

  test("an event stream with nothing to say yet opens at once (an SSE comment first), its events after", async () => {
    // (as Rust does: its headers at once, its first bytes 15 s later; Bun alone held the headers until those bytes)
    const { createServer } = await import("node:http");
    const quiet = createServer((_req, res) => {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.flushHeaders();
      setTimeout(() => res.end("data: late\n\n"), 1500);
    });
    await new Promise<void>((ok) => quiet.listen(0, "127.0.0.1", () => ok()));
    const port = (quiet.address() as { port: number }).port;
    const f = app({ base: `http://127.0.0.1:${port}` }, {} as never, {} as never, {} as never, {} as never, {} as never, {} as never, "").listen(0);
    const t = performance.now();
    const r = await fetch(`http://127.0.0.1:${f.server!.port}/capikoma/api/events`);
    expect([r.status, r.headers.get("content-type")]).toEqual([200, "text/event-stream"]);
    expect(performance.now() - t).toBeLessThan(800);
    expect(await r.text()).toBe(":\n\ndata: late\n\n");
    f.stop();
    quiet.close();
  });

  test("behind the proxy in front, its x-forwarded-* reach Rust as they came: https, and the person's address last", async () => {
    const r = await fetch(`http://127.0.0.1:${front.port}/capikoma/api/x`, { headers: { "x-forwarded-for": "203.0.113.7", "x-forwarded-proto": "https" } });
    const v = (await r.json()) as { fwd: string; proto: string };
    expect([v.fwd, v.proto]).toEqual(["203.0.113.7", "https"]);
  });

  test("every cookie Rust sets comes back, each on its own", async () => {
    const r = await fetch(at("/capikoma/api/me"));
    expect(r.headers.getSetCookie()).toEqual(["vs_session=abc; Path=/; HttpOnly", "other=1; Path=/"]);
  });

  test("Rust's status stays its own", async () => {
    expect((await fetch(at("/capikoma/api/missing"))).status).toBe(404);
  });

  test("the event stream arrives as it goes, not at the end", async () => {
    const r = await fetch(at("/capikoma/api/events"));
    expect(r.headers.get("content-type")).toBe("text/event-stream");
    const reader = r.body!.getReader();
    // (the comment that opens it, then the first event, before the others are sent)
    let first = "";
    while (!first.includes("data: 1")) first += new TextDecoder().decode((await reader.read()).value);
    expect(first).toBe(":\n\ndata: 1\n\n");
    let rest = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      rest += new TextDecoder().decode(value);
    }
    expect(rest).toBe("data: 2\n\ndata: 3\n\n");
  });

  test("its own route answers without Rust", async () => {
    expect(await (await fetch(at("/capikoma/api/ts/health"))).json()).toMatchObject({ ok: true, server: "ts" });
  });

  test("Rust down: a 502 the app can say", async () => {
    const a = app({ base: "http://127.0.0.1:9" }, {} as never, {} as never, {} as never, {} as never, {} as never, {} as never, "").listen(0);
    const r = await fetch(`http://127.0.0.1:${a.server!.port}/capikoma/api/me`);
    expect(r.status).toBe(502);
    expect(((await r.json()) as { error: string }).error).toContain("no responde");
    a.stop();
  });
});

test("a gzipped answer comes through as it is: its body and its content-encoding agree", async () => {
  const r = await fetch(`http://127.0.0.1:${front.port}/capikoma/api/kit`, { headers: { "accept-encoding": "gzip" }, decompress: false } as RequestInit);
  expect(r.headers.get("content-encoding")).toBe("gzip");
  const raw = new Uint8Array(await r.arrayBuffer());
  expect(new TextDecoder().decode(Bun.gunzipSync(raw)).slice(0, 8)).toBe("8BPS8BPS");
});

test("a person who goes away closes what was open to Rust for them: an endless event stream doesn't stay held", async () => {
  // (Bun's client holds 256 at most: held streams of apps gone filled it and every call waited, «no se pudo conectar»)
  const { createServer } = await import("node:http");
  let open = 0;
  const endless = createServer((req, res) => {
    open++;
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.flushHeaders();
    const t = setInterval(() => res.write(": ping\n\n"), 50);
    req.socket.on("close", () => {
      clearInterval(t);
      open--;
    });
  });
  await new Promise<void>((ok) => endless.listen(0, "127.0.0.1", () => ok()));
  const port = (endless.address() as { port: number }).port;
  const f = app({ base: `http://127.0.0.1:${port}` }, {} as never, {} as never, {} as never, {} as never, {} as never, {} as never, "").listen(0);
  const { connect } = await import("node:net");
  // (a raw socket, closed as an app that quits closes it)
  for (let i = 0; i < 3; i++) {
    const s = connect(f.server!.port!, "127.0.0.1");
    await new Promise<void>((ok) => s.on("connect", () => ok()));
    s.write("GET /capikoma/api/events HTTP/1.1\r\nHost: x\r\n\r\n");
    await new Promise<void>((ok) => s.once("data", () => ok()));
    s.destroy();
  }
  await Bun.sleep(500);
  expect(open).toBe(0);
  f.stop(true);
  endless.close();
});

test("a session holds its newest few event streams: the older ones are closed, at Rust's end too", async () => {
  const { createServer } = await import("node:http");
  const { STREAMS_PER_SESSION } = await import("../src/proxy");
  let open = 0;
  const endless = createServer((req, res) => {
    open++;
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.flushHeaders();
    const t = setInterval(() => res.write(": ping\n\n"), 50);
    req.socket.on("close", () => {
      clearInterval(t);
      open--;
    });
  });
  await new Promise<void>((ok) => endless.listen(0, "127.0.0.1", () => ok()));
  const port = (endless.address() as { port: number }).port;
  const f = app({ base: `http://127.0.0.1:${port}` }, {} as never, {} as never, {} as never, {} as never, {} as never, {} as never, "").listen(0);
  const url = `http://127.0.0.1:${f.server!.port}/capikoma/api/events`;
  const mine = [];
  for (let i = 0; i < STREAMS_PER_SESSION + 2; i++) {
    const r = await fetch(url, { headers: { cookie: "vs_session=s1" } });
    mine.push(r.body!.getReader());
    await mine[i]!.read();
  }
  // (another session's stays)
  const other = (await fetch(url, { headers: { cookie: "vs_session=s2" } })).body!.getReader();
  await other.read();
  await Bun.sleep(300);
  expect(open).toBe(STREAMS_PER_SESSION + 1);
  // (the oldest ended for the app: it reconnects as after any drop)
  let first = "";
  for (;;) {
    const { done, value } = await mine[0]!.read();
    if (done) break;
    first += new TextDecoder().decode(value);
  }
  expect(first.length).toBeLessThan(10_000);
  for (const r of [...mine, other]) await r.cancel().catch(() => {});
  f.stop(true);
  endless.close();
});
