create table if not exists portal_cx_issues (
  id uuid primary key default gen_random_uuid(),
  customer_id uuid not null references customers(id) on delete cascade,
  canonical_id text not null,
  title text not null,
  description text not null default '',
  first_seen_at timestamptz not null default now(),
  last_seen_at timestamptz not null default now(),
  status text not null default 'open' check(status in ('open','review','fixed','dismissed')),
  unique(customer_id,canonical_id)
);
create table if not exists portal_cx_issue_occurrences (
  id uuid primary key default gen_random_uuid(),
  issue_id uuid not null references portal_cx_issues(id) on delete cascade,
  score_id uuid not null references portal_cx_scores(id) on delete cascade,
  occurrence_date date not null,
  summary text not null default '',
  after_fix boolean not null default false,
  unique(issue_id,score_id)
);
create index if not exists portal_cx_issue_daily on portal_cx_issue_occurrences(occurrence_date,issue_id);
create table if not exists portal_cx_issue_proposals (
  id uuid primary key default gen_random_uuid(),
  issue_id uuid not null references portal_cx_issues(id) on delete cascade,
  proposed_fix text not null,
  approval_actor text,
  approval_ref text unique,
  approved_at timestamptz,
  applied_at timestamptz,
  fixed_at timestamptz,
  status text not null default 'pending' check(status in ('pending','approved','claimed','fixed','failed','rejected')),
  claimed_at timestamptz,
  report_date date,
  validation_evidence text not null default '',
  validation_result text not null default '',
  validation_ref text not null default '',
  release_version text not null default '',
  report_status text not null default 'pending' check(report_status in ('pending','sent','failed')),
  report_ref text,
  created_at timestamptz not null default now(),
  check(status not in ('approved','claimed','fixed') or (approval_actor is not null and approval_ref is not null and approved_at is not null)),
  check(status not in ('claimed','fixed') or claimed_at is not null),
  check(status <> 'fixed' or fixed_at is not null)
);
alter table portal_cx_issue_proposals add column if not exists validation_ref text not null default '';
alter table portal_cx_issue_proposals add column if not exists release_version text not null default '';
do $$ begin
  if not exists(select 1 from pg_constraint where conname='portal_cx_issue_proposals_verified_fix') then
    alter table portal_cx_issue_proposals add constraint portal_cx_issue_proposals_verified_fix
      check(status <> 'fixed' or (fixed_at is not null and validation_result='passed' and btrim(validation_evidence)<>'' and btrim(validation_ref)<>'' and btrim(release_version)<>'')) not valid;
  end if;
end $$;
create table if not exists portal_cx_daily_reports (
  report_date date primary key,
  status text not null default 'pending' check(status in ('pending','sent','failed')),
  external_ref text,
  body text not null default '',
  sent_at timestamptz
);
create or replace view portal_cx_issue_daily_counts as
select issue_id,occurrence_date,count(*) as occurrence_count,
       count(*) filter(where after_fix) as after_fix_count
from portal_cx_issue_occurrences group by issue_id,occurrence_date;
alter table portal_cx_scores add column if not exists classified_at timestamptz;
alter table portal_cx_scores add column if not exists classified_hash text;
