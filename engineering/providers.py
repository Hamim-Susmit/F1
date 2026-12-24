"""Append-only provider receipts. Unknown publication times stay unknown."""

import base64
import gzip
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).parent
OPEN = "https://api.openf1.org/v1/"
WEATHER = (
    "?latitude=24.47&longitude=54.60&start_date=2026-12-04&end_date=2026-12-06"
    "&hourly=temperature_2m,precipitation,wind_speed_10m&timezone=UTC"
)
SOURCES = {
    "calendar": OPEN + "sessions?year=2026",
    "history": "https://archive-api.open-meteo.com/v1/archive" + WEATHER,
    "forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast" + WEATHER,
    "classification": "https://api.jolpi.ca/ergast/f1/2026/23/results/",
}
FEEDS = (
    "drivers",
    "laps",
    "stints",
    "pit",
    "weather",
    "race_control",
    "session_result",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def now():
    return datetime.now(UTC).isoformat()


def retain(folder, name, url, data, retrieved=None, published=None):
    """Identical payloads reuse the first receipt. Corrections create siblings."""
    sha = digest(data)
    path = folder / name / (sha + ".json.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        receipt = dict(
            name=name,
            url=url,
            sha256=sha,
            retrieved=retrieved,
            published=published,
            captured=now(),
            body=base64.b64encode(data).decode(),
        )
        with path.open("xb") as f:
            f.write(gzip.compress(canonical(receipt), mtime=0))
    return str(path.relative_to(folder))


def read(folder, manifest):
    payload, provenance = {}, {}
    for name, relative in manifest.items():
        record = json.loads(
            gzip.decompress(
                folder.read(relative)
                if hasattr(folder, "read")
                else (folder / relative).read_bytes()
            )
        )
        body = base64.b64decode(record.pop("body"), validate=True)
        if record["name"] != name or digest(body) != record["sha256"]:
            raise ValueError(f"Broken receipt {name}")
        payload[name] = json.loads(body)
        provenance[name] = record
    return payload, provenance


def collect(folder):
    """Refresh the reference weekend without overwriting the released manifest."""
    manifest = {}

    def take(name, url):
        for delay in (2, 10, 60):
            time.sleep(delay)
            try:
                with urlopen(url, timeout=60) as response:
                    body = response.read()
                json.loads(body)
                manifest[name] = retain(folder, name, url, body, now())
                return json.loads(body)
            except OSError:
                if delay == 60:
                    raise

    calendar = take("calendar", SOURCES["calendar"])
    for s in calendar:
        if s["meeting_key"] == 1302 and not s.get("is_cancelled"):
            for feed in FEEDS:
                key = s["session_key"]
                take(f"{key}-{feed}", f"{OPEN}{feed}?session_key={key}")
    for name, url in SOURCES.items():
        if name != "calendar":
            take(name, url)
    return manifest


def fast_rows(laps):
    """FastF1 Session.laps columns, preserving null sectors and tyre metadata."""
    rows = []
    for row in laps.itertuples():

        def seconds(value):
            return None if value != value or value is None else value.total_seconds()

        rows.append(
            dict(
                car=int(row.DriverNumber),
                lap=int(row.LapNumber),
                seconds=seconds(row.LapTime),
                s1=seconds(row.Sector1Time),
                s2=seconds(row.Sector2Time),
                s3=seconds(row.Sector3Time),
                compound=str(row.Compound or "UNKNOWN"),
                age=None if row.TyreLife != row.TyreLife else float(row.TyreLife),
            )
        )
    if not rows:
        raise ValueError("FastF1 returned no laps")
    return rows


def fast_capture(folder, year, round_no, session):
    import fastf1

    event = fastf1.get_session(year, round_no, session)
    event.load(telemetry=False, weather=False, messages=False)
    return retain(
        folder,
        f"fast-{year}-{round_no}-{session}",
        f"fastf1:{fastf1.__version__}:{event.api_path}",
        canonical(fast_rows(event.laps)),
        now(),
    )


def verify_fia(folder):
    """Locally retain source PDFs. A changed hash requires review before promotion."""
    for record in json.loads((ROOT / "fia.json").read_text()):
        with urlopen(record["url"], timeout=60) as response:
            content = response.read()
        retain(folder, record["id"], record["url"], content, now(), record["issued"])
        if digest(content) != record["sha256"]:
            raise ValueError("Review new FIA edition: " + record["id"])


if __name__ == "__main__":
    import sys

    action, folder = sys.argv[1], Path(sys.argv[2])
    if action == "refresh":
        m = collect(folder)
        path = folder / (digest(canonical(m)) + ".json")
        path.write_bytes(canonical(m))
        print(path)
    elif action == "fast":
        manifest = json.loads(Path(sys.argv[3]).read_text())
        manifest["fast-2026-23-R"] = fast_capture(folder, 2026, 23, "R")
        (folder / (digest(canonical(manifest)) + ".json")).write_bytes(
            canonical(manifest)
        )
    elif action == "fia":
        verify_fia(folder)
    else:
        raise SystemExit("Choose refresh, fast or fia")
