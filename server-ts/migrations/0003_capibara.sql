-- CreateTable
CREATE TABLE "CapibaraLink" (
    "userId" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    "sesion" TEXT NOT NULL,
    "capibaraId" INTEGER NOT NULL,
    "username" TEXT NOT NULL,
    "avatar" TEXT NOT NULL DEFAULT '',
    "scan" INTEGER,
    "team" TEXT
);
