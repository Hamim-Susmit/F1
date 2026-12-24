"""Offline release gate and per-provider outage drill."""

import argparse
import copy
import csv
import gzip
import json
import os
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

from .pipeline import Conflict, compare_fast, reconcile, records, require, sources
from .providers import ROOT, canonical, digest, read

POLICY = {
    "OpenF1": "withheld",
    "F1DB": "withheld",
    "Jolpica": "F1DB + OpenF1",
    "Open-Meteo": "track sensors only",
    "FIA": "no rulings",
    "FastF1": "OpenF1 timing only",
}


def check(tables, expected):
    actual = {}
    for row in tables["sessions"]:
        sid = row["sid"]
        block = {
            k: [r for r in tables[k] if r["sid"] == sid]
            for k in (
                "entries",
                "laps",
                "stints",
                "stops",
                "weather",
                "control",
                "results",
            )
        }
        actual[sid] = {k: len(v) for k, v in block.items()}
        actual[sid].update(
            car_total=sum(r["car"] for r in block["entries"]),
            lap_ms=sum(round(1000 * (r["seconds"] or 0)) for r in block["laps"]),
            laps_completed=sum(r["completed"] or 0 for r in block["results"]),
        )
    require(actual == expected, "raw to cleaned totals differ")
    return actual


def trial(feeds, identity, without=None):
    data = copy.deepcopy(feeds)
    if without == "Jolpica":
        data.pop("classification")
    elif without == "Open-Meteo":
        data.pop("history")
        data.pop("forecast")
    elif without == "OpenF1":
        data = {}
    try:
        tables, counts = reconcile(data, identity if without != "F1DB" else {}, without)
        if "fast-2026-23-R" in data and without != "FastF1":
            compare_fast(data["fast-2026-23-R"], tables)
        check(tables, counts)
        return tables, counts
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        raise Conflict(str(exc)) from exc


def faults(feeds, identity):
    tests = {}
    for name in (
        "duplicate",
        "partial",
        "timestamp",
        "unit",
        "schema",
        "range",
        "conflict",
    ):
        bad = copy.deepcopy(feeds)
        if name == "duplicate":
            bad["11436-laps"].append(bad["11436-laps"][0])
        elif name == "partial":
            bad["11436-drivers"].pop()
        elif name == "timestamp":
            next(s for s in bad["calendar"] if s["session_key"] == 11436)[
                "date_start"
            ] = "2026-12-05T13:00:00Z"
        elif name == "unit":
            bad["forecast"]["hourly_units"]["temperature_2m"] = "F"
        elif name == "schema":
            del bad["11436-laps"][0]["duration_sector_1"]
        elif name == "range":
            bad["11436-weather"][0]["rainfall"] = 2
        else:
            bad["classification"]["MRData"]["RaceTable"]["Races"][0]["Results"][0][
                "grid"
            ] = "1"
        try:
            trial(bad, identity)
        except Conflict as exc:
            tests[name] = str(exc)
            continue
        raise AssertionError(name)
    return tests


def load(conn, tables, counts, metadata, raw, parent=None):
    from psycopg import sql
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb

    rev = digest(canonical([metadata, tables]))
    with conn.transaction():
        conn.execute((ROOT / "warehouse.sql").read_text())
        inserted = conn.execute(
            "INSERT INTO revision(rev,parent,inputs) VALUES (%s,%s,%s) "
            "ON CONFLICT DO NOTHING RETURNING rev",
            (rev, parent, Jsonb(metadata)),
        ).fetchone()
        if inserted:
            for name, m in metadata["receipts"].items():
                require(digest(raw[name]) == m["sha256"], "changed raw response")
                conn.execute(
                    "INSERT INTO raw_response VALUES (%s,%s) ON CONFLICT DO NOTHING",
                    (m["sha256"], raw[name]),
                )
                conn.execute(
                    "INSERT INTO receipt VALUES (%s,%s,%s,%s)",
                    (rev, name, m["sha256"], Jsonb(m)),
                )
            for name, rows in tables.items():
                q = sql.SQL(
                    "INSERT INTO {0} SELECT * FROM jsonb_populate_recordset(NULL::{0},%s)"
                ).format(sql.Identifier(name))
                conn.execute(q, (Jsonb([dict(r, rev=rev) for r in rows]),))
        for name, rows in tables.items():
            n = conn.execute(
                sql.SQL("SELECT count(*) FROM {} WHERE rev=%s").format(
                    sql.Identifier(name)
                ),
                (rev,),
            ).fetchone()[0]
            require(n == len(rows), f"{name} count")
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM session_audit_v1 WHERE rev=%s", (rev,))
            actual = {}
            for r in cur:
                del r["rev"]
                sid = r.pop("sid")
                actual[sid] = r
            require(actual == counts, "SQL per-session mismatch")
    return rev


def run(db, postgres=False, output=None, manifest=None, parent=None):
    import base64

    if manifest:
        loc = manifest.parent
        try:
            index = json.loads(manifest.read_text())
            required = set(sources()[0])
            require(
                required <= set(index) <= required | {"fast-2026-23-R"},
                "incomplete or unknown manifest",
            )
            for name, rel in index.items():
                require(
                    (loc / rel).resolve().is_relative_to(loc.resolve()),
                    "invalid receipt path",
                )
            feeds, meta = read(loc, index)
            raw = {
                k: base64.b64decode(
                    json.loads(gzip.decompress((loc / v).read_bytes()))["body"]
                )
                for k, v in index.items()
            }
        except Exception as exc:
            quarantine(manifest, str(exc))
            raise
    else:
        feeds, meta = sources()
        with zipfile.ZipFile(ROOT / "weekend.zip") as z:
            raw = {
                k: base64.b64decode(json.loads(gzip.decompress(z.read(v)))["body"])
                for k, v in json.loads(z.read("manifest.json")).items()
            }
    with sqlite3.connect(db) as conn:
        identity = records(conn)
        history = identity["historical"]
        expected = conn.execute(
            "SELECT (SELECT count(*) FROM races_race_results)+(SELECT count(*) FROM races_sprint_race_results)"
        ).fetchone()[0]
        require(len(history) == expected, "entry loss")
        require(sum(h["sharedCar"] == "true" for h in history) == 127, "shared drives")
        require(
            len({h["constructorId"] for h in history if h["team_ref"]}) > 1,
            "team history",
        )
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.with_name("unresolved.csv").open("w", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=identity["historical"][0], lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(
                r for r in identity["historical"] if r["state"] != "linked"
            )
    try:
        tables, counts = trial(feeds, identity)
    except Conflict as exc:
        if manifest:
            quarantine(manifest, str(exc))
        raise
    metadata = {
        "receipts": meta,
        "identity": digest(canonical(identity)),
        "documents": digest((ROOT / "fia.json").read_bytes()),
        "model_output": digest(Path("backtest/predictions.csv").read_bytes()),
    }
    rev = digest(canonical([metadata, tables]))
    outcomes = {}
    # Fault injections use the frozen reference, never mutate a live revision.
    reference, _ = sources()

    for provider, expected in POLICY.items():
        try:
            replay, _ = trial(feeds, identity, provider)
        except Conflict as exc:
            require(expected == "withheld", provider)
            outcomes[provider] = str(exc)
        else:
            require(expected != "withheld", provider)
            if provider == "FIA":
                require(not replay["penalties"] and not replay["documents"], provider)
            if provider == "Open-Meteo":
                require(not replay["regional"], provider)
            outcomes[provider] = expected
    report = dict(
        revision=rev,
        fastf1="verified" if "fast-2026-23-R" in feeds else "unavailable",
        session_checks=counts,
        counts={k: len(v) for k, v in tables.items()},
        outage=outcomes,
        quarantined=faults(reference, identity),
        link_states=Counter(r["state"] for r in identity["historical"]),
    )
    if postgres:
        import psycopg

        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
            for _ in range(2):
                require(
                    load(conn, tables, counts, metadata, raw, parent) == rev,
                    "non-repeatable release",
                )
            # Prove one changed response yields a linked revision, then roll back the drill.
            with conn.transaction(force_rollback=True):
                test = copy.deepcopy(feeds)
                test["11436-weather"][0]["air_temperature"] += 0.1
                corrected, checks = trial(test, identity)
                changed = canonical(test["11436-weather"])
                clone = copy.deepcopy(metadata)
                clone["receipts"]["11436-weather"]["sha256"] = digest(changed)
                revision = load(
                    conn,
                    corrected,
                    checks,
                    clone,
                    {**raw, "11436-weather": changed},
                    rev,
                )
                require(revision != rev, "correction lost")
                require(
                    conn.execute(
                        "SELECT parent FROM race_ingest.revision WHERE rev=%s",
                        (revision,),
                    ).fetchone()
                    == (rev,),
                    "missing parent",
                )
            require(
                conn.execute(
                    "SELECT count(*) FROM race_ingest.revision WHERE rev=%s",
                    (revision,),
                ).fetchone()[0]
                == 0,
                "rollback failed",
            )
            print(
                "PostgreSQL twice, per-session totals, corrected revision and rollback passed"
            )
    if output:
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(rev, report["counts"], report["link_states"])


def quarantine(manifest, reason):
    key = digest(manifest.read_bytes())
    q = manifest.parent / "quarantine"
    q.mkdir(exist_ok=True)
    path = q / (key + ".json")
    if not path.exists():
        path.write_bytes(canonical(dict(manifest=manifest.name, reason=reason)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db")
    parser.add_argument("--parent")
    parser.add_argument("--postgres", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    run(**vars(parser.parse_args()))
