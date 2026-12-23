import hmac
import re
from pathlib import Path
from urllib.parse import urlparse

import psycopg

ENV_FILE = Path("/etc/serendibai/cloud-test.env")
EXPECTED_HOSTS = {
    "ep-green-rice-bebwqiqx.c-9.us-east-2.aws.neon.tech",
    "ep-green-rice-bebwqiqx-pooler.c-9.us-east-2.aws.neon.tech",
}
REQUIRED_COLUMNS = {
    "portal_cx_scores": {"source", "source_id", "contact_phone", "transcript", "score", "flagged"},
    "portal_cx_issues": {"id", "title", "status"},
    "portal_cx_issue_occurrences": {"issue_id", "score_id"},
    "portal_cx_issue_proposals": {"validation_result", "validation_evidence", "validation_ref", "release_version"},
}


def load_environment():
    values = {}
    for line in ENV_FILE.read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator and key in {
            "DATABASE_URL",
            "CLOUD_TEST_ENV_TOKEN",
            "PHONE_NUMBER_ID",
            "CLOUD_TEST_ALLOWED_PHONES",
            "CLOUD_TEST_ALLOW_ANY",
        }:
            if key in values:
                raise RuntimeError("Ambiguous test environment configuration")
            values[key] = value.strip().strip("\"'")
    if values.get("PHONE_NUMBER_ID") != "912218691985795" or values.get("CLOUD_TEST_ALLOW_ANY") != "0":
        raise RuntimeError("Test account guard failed")
    allowed = [re.sub(r"\D", "", phone) for phone in values.get("CLOUD_TEST_ALLOWED_PHONES", "").split(",")]
    allowed = [phone for phone in allowed if phone]
    if len(allowed) != 1 or not re.fullmatch(r"\d{10,15}", allowed[0]) or not allowed[0].endswith("0708"):
        raise RuntimeError("Test allowlist guard failed")
    token = values.get("CLOUD_TEST_ENV_TOKEN", "")
    database_url = values.get("DATABASE_URL", "")
    if not token or not database_url or (urlparse(database_url).hostname or "").lower() not in EXPECTED_HOSTS:
        raise RuntimeError("Test database endpoint guard failed")
    return database_url, token


def verify_marker(db, token):
    row = db.execute("select token from portal_test_environment limit 1").fetchone()
    if not row or not hmac.compare_digest(row[0], token):
        raise RuntimeError("Test database marker guard failed")


def apply_schema(db):
    for name in ("cx_scores.sql", "cx_issues.sql"):
        db.execute(Path(__file__).with_name(name).read_text(), prepare=False)


def verify_schema(db):
    for table, required in REQUIRED_COLUMNS.items():
        columns = {
            row[0]
            for row in db.execute(
                "select column_name from information_schema.columns where table_schema=current_schema() and table_name=%s",
                (table,),
            ).fetchall()
        }
        if not required.issubset(columns):
            raise RuntimeError("CX schema verification failed")
    db.execute("""select s.id,portal_metric_phone(s.contact_phone),s.source,s.transcript,s.score,s.flagged,
        coalesce(jsonb_agg(i.title) filter(where i.id is not null),'[]'::jsonb)
        from portal_cx_scores s left join portal_cx_issue_occurrences o on o.score_id=s.id
        left join portal_cx_issues i on i.id=o.issue_id
        where not exists(select 1 from portal_metric_excluded_contacts x
          where portal_metric_phone(x.phone)=portal_metric_phone(s.contact_phone))
        group by s.id order by s.conversation_ended_at desc limit 1""").fetchone()


def main():
    database_url, token = load_environment()
    with psycopg.connect(database_url, connect_timeout=8) as db:
        verify_marker(db, token)
        apply_schema(db)
    with psycopg.connect(database_url, connect_timeout=8, options="-c default_transaction_read_only=on") as db:
        verify_marker(db, token)
        verify_schema(db)
    print("TEST_CX_ENVIRONMENT_GUARDS=true")
    print("TEST_CX_SCHEMA_APPLIED=true")
    print("TEST_CX_READ_ONLY_SMOKE=true")


if __name__ == "__main__":
    main()
