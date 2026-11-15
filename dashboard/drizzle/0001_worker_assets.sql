CREATE TABLE IF NOT EXISTS worker_assets (
  key TEXT NOT NULL,
  part INTEGER NOT NULL,
  mime TEXT NOT NULL,
  bytes BLOB NOT NULL,
  PRIMARY KEY (key, part)
);
