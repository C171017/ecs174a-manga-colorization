import { sqliteTable, text } from 'drizzle-orm/sqlite-core';
export const architectures = sqliteTable('architectures', { id: text('id').primaryKey(), hash: text('hash').notNull(), payload: text('payload').notNull(), createdAt: text('created_at').notNull() });
export const runs = sqliteTable('runs', { id: text('id').primaryKey(), runId: text('run_id').notNull(), architectureId: text('architecture_id').notNull().references(()=>architectures.id), hash: text('hash').notNull(), payload: text('payload').notNull(), createdAt: text('created_at').notNull() });
export const settings = sqliteTable('settings', { key: text('key').primaryKey(), value: text('value').notNull() });
