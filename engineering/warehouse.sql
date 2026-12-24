CREATE SCHEMA IF NOT EXISTS race_ingest;
SET LOCAL search_path = race_ingest, pg_catalog;
CREATE TABLE IF NOT EXISTS revision (
    rev text PRIMARY KEY, parent text REFERENCES revision,
    inputs jsonb NOT NULL, captured timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS raw_response (
    sha text PRIMARY KEY, body bytea NOT NULL
);
CREATE TABLE IF NOT EXISTS receipt (
    rev text REFERENCES revision, name text, sha text REFERENCES raw_response,
    metadata jsonb NOT NULL, PRIMARY KEY(rev,name)
);
CREATE TABLE IF NOT EXISTS sessions (
    rev text REFERENCES revision, sid text, season int NOT NULL, rnd int NOT NULL,
    kind text NOT NULL, start timestamptz NOT NULL, end_at timestamptz NOT NULL,
    session_key int NOT NULL, meeting int NOT NULL, circuit text NOT NULL,
    layout text NOT NULL, race_id text NOT NULL, PRIMARY KEY(rev,sid),
    UNIQUE(rev,session_key), CHECK(end_at>start)
);
CREATE TABLE IF NOT EXISTS entries (
    rev text, sid text, car int, driver text NOT NULL, team text NOT NULL,
    code text NOT NULL, source_team text NOT NULL, PRIMARY KEY(rev,sid,car,driver),
    FOREIGN KEY(rev,sid) REFERENCES sessions
);
CREATE TABLE IF NOT EXISTS laps (
    rev text,sid text,car int,lap int CHECK(lap>0),seconds numeric CHECK(seconds>=0),
    s1 numeric,s2 numeric,s3 numeric,observed timestamptz, PRIMARY KEY(rev,sid,car,lap),
    FOREIGN KEY(rev,sid) REFERENCES sessions
);
CREATE TABLE IF NOT EXISTS stints (
    rev text,sid text,car int,stint int,start_lap int NOT NULL,end_lap int NOT NULL,
    compound text,age numeric CHECK(age>=0), PRIMARY KEY(rev,sid,car,stint),
    CHECK(end_lap>=start_lap),FOREIGN KEY(rev,sid) REFERENCES sessions
);
CREATE TABLE IF NOT EXISTS stops (
    rev text,sid text,car int,lap int,lane_s numeric,stationary_s numeric,observed timestamptz,
    PRIMARY KEY(rev,sid,car,lap),FOREIGN KEY(rev,sid) REFERENCES sessions
);
CREATE TABLE IF NOT EXISTS weather (
    rev text,sid text,observed timestamptz,track_c numeric,air_c numeric,rain int,
    PRIMARY KEY(rev,sid,observed),FOREIGN KEY(rev,sid) REFERENCES sessions
);
CREATE TABLE IF NOT EXISTS control (
    rev text,sid text,seq int,observed timestamptz,category text,flag text,car int,message text,
    PRIMARY KEY(rev,sid,seq),FOREIGN KEY(rev,sid) REFERENCES sessions
);
CREATE TABLE IF NOT EXISTS results (
    rev text,sid text,car int,position int,completed int,dnf boolean,dsq boolean,
    PRIMARY KEY(rev,sid,car),FOREIGN KEY(rev,sid) REFERENCES sessions
);
CREATE TABLE IF NOT EXISTS documents (
    rev text REFERENCES revision,id text,kind text,url text,sha256 text,issued timestamptz,
    published timestamptz,retrieved timestamptz,approval date,section text,issue int,revision int,
    car int,seconds int,incident timestamptz,PRIMARY KEY(rev,id)
);
CREATE TABLE IF NOT EXISTS penalties (
    rev text,sid text,doc text,car int,seconds int,incident timestamptz,
    PRIMARY KEY(rev,sid,doc),FOREIGN KEY(rev,sid) REFERENCES sessions,
    FOREIGN KEY(rev,doc) REFERENCES documents
);
CREATE TABLE IF NOT EXISTS forecasts (
    rev text,sid text,driver text,stage text,version text,issued timestamptz,pick int,podium numeric,
    CHECK(podium BETWEEN 0 AND 1),CHECK(stage='retrospective' OR issued IS NOT NULL),
    PRIMARY KEY(rev,sid,driver,stage,version),FOREIGN KEY(rev,sid) REFERENCES sessions
);
CREATE TABLE IF NOT EXISTS regional (
    rev text REFERENCES revision,product text,valid_at timestamptz,issued timestamptz,
    air_c numeric,mm numeric,wind_kmh numeric,PRIMARY KEY(rev,product,valid_at)
);
CREATE OR REPLACE VIEW session_audit_v1 AS
SELECT s.rev,s.sid,
 (SELECT count(*) FROM entries WHERE rev=s.rev AND sid=s.sid) entries,
 (SELECT count(*) FROM laps WHERE rev=s.rev AND sid=s.sid) laps,
 (SELECT count(*) FROM stints WHERE rev=s.rev AND sid=s.sid) stints,
 (SELECT count(*) FROM stops WHERE rev=s.rev AND sid=s.sid) stops,
 (SELECT count(*) FROM weather WHERE rev=s.rev AND sid=s.sid) weather,
 (SELECT count(*) FROM control WHERE rev=s.rev AND sid=s.sid) control,
 (SELECT count(*) FROM results WHERE rev=s.rev AND sid=s.sid) results,
 (SELECT sum(round(seconds*1000))::bigint FROM laps WHERE rev=s.rev AND sid=s.sid) lap_ms,
 (SELECT sum(car) FROM entries WHERE rev=s.rev AND sid=s.sid) car_total,
 (SELECT sum(completed) FROM results WHERE rev=s.rev AND sid=s.sid) laps_completed
FROM sessions s;
CREATE OR REPLACE VIEW stint_pace_v1 AS
SELECT l.rev,l.sid,l.car,s.stint,s.compound,count(l.seconds) AS timed_laps,
       percentile_cont(.5) WITHIN GROUP (ORDER BY l.seconds) AS median_seconds
FROM laps l JOIN stints s USING(rev,sid,car)
WHERE l.lap BETWEEN s.start_lap AND s.end_lap
GROUP BY l.rev,l.sid,l.car,s.stint,s.compound;
