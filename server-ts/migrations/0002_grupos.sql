-- CreateTable
CREATE TABLE "GroupHere" (
    "userId" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    "scan" INTEGER NOT NULL
);

-- CreateTable
CREATE TABLE "GroupOwn" (
    "userId" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT
);

-- CreateTable
CREATE TABLE "Counter" (
    "name" TEXT NOT NULL PRIMARY KEY,
    "value" INTEGER NOT NULL
);
