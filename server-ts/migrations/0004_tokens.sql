-- RedefineTables
PRAGMA defer_foreign_keys=ON;
PRAGMA foreign_keys=OFF;
CREATE TABLE "new_AgentToken" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "name" TEXT NOT NULL,
    "hash" TEXT NOT NULL,
    "projects" TEXT NOT NULL,
    "newWorks" BOOLEAN NOT NULL DEFAULT false,
    "perms" TEXT NOT NULL,
    "by" TEXT NOT NULL,
    "userId" INTEGER,
    "created" BIGINT NOT NULL,
    "used" BIGINT NOT NULL DEFAULT 0,
    "calls" INTEGER NOT NULL DEFAULT 0,
    "expires" BIGINT NOT NULL DEFAULT 0,
    "revoked" BIGINT NOT NULL DEFAULT 0,
    "data" TEXT NOT NULL DEFAULT '',
    CONSTRAINT "AgentToken_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User" ("id") ON DELETE SET NULL ON UPDATE CASCADE
);
INSERT INTO "new_AgentToken" ("by", "calls", "created", "expires", "hash", "id", "name", "newWorks", "perms", "projects", "revoked", "used", "userId") SELECT "by", "calls", "created", "expires", "hash", "id", "name", "newWorks", "perms", "projects", "revoked", "used", "userId" FROM "AgentToken";
DROP TABLE "AgentToken";
ALTER TABLE "new_AgentToken" RENAME TO "AgentToken";
CREATE UNIQUE INDEX "AgentToken_hash_key" ON "AgentToken"("hash");
PRAGMA foreign_keys=ON;
PRAGMA defer_foreign_keys=OFF;
