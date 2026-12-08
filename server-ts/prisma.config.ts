import { defineConfig } from "prisma/config";

export default defineConfig({
  schema: "prisma/schema.prisma",
  datasource: { url: process.env.CAPIKOMA_TS_DB ?? "file:./capikoma.db" },
});
