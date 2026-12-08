# capikoma-ts

The server moving from Rust to Bun + Elysia + Prisma (TypeScript), one group of routes at a time
(`las notas del equipo` §4). Today: Bun in front, every route passed to Rust as it came (cookies, body,
streamed answers); its own `/capikoma/api/ts/health`.

    bun install
    bun test
    CAPIKOMA_RUST_URL=http://127.0.0.1:7878 CAPIKOMA_TS_PORT=7879 bun start
