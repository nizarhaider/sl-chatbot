create table if not exists portal_cx_scores (
  id uuid primary key default gen_random_uuid(), source text not null check(source in ('voice','chat')),
  source_id text not null, customer_id uuid not null references customers(id) on delete cascade,
  agent_id uuid, contact_phone text not null default '', conversation_started_at timestamptz not null,
  conversation_ended_at timestamptz not null, transcript text not null, transcript_hash text not null,
  score smallint not null check(score between 0 and 10), flagged boolean not null,
  summary text not null, issues jsonb not null default '[]', model text not null,
  created_at timestamptz not null default now(), updated_at timestamptz not null default now(),
  unique(source,source_id)
);
create table if not exists portal_cx_score_runs (
  run_date date primary key, status text not null check(status in ('running','succeeded','failed')),
  started_at timestamptz not null default now(), finished_at timestamptz, scored integer not null default 0,
  skipped integer not null default 0, error text
);
create index if not exists portal_cx_scores_recent on portal_cx_scores(conversation_ended_at desc,id);
create index if not exists portal_cx_scores_workspace_recent on portal_cx_scores(customer_id,conversation_ended_at desc,id);
create index if not exists portal_messages_cx_candidates on portal_messages(created_at,id);
create index if not exists portal_messages_cx_history on portal_messages(
  customer_id,(coalesce(connection_id,agent_id)),
  (portal_metric_phone(coalesce(nullif(display_phone,''),nullif(contact_phone,''),peer_jid))),created_at,id
);
