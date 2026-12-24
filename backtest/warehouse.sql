CREATE SCHEMA IF NOT EXISTS race_lab;
CREATE TABLE IF NOT EXISTS race_lab.event (
    raced_on date PRIMARY KEY, season int NOT NULL, round_no int NOT NULL,
    circuit text NOT NULL, session_key integer UNIQUE NOT NULL,
    track_c real NOT NULL, wet int CHECK(wet IN (0,1)) NOT NULL,
    UNIQUE (season, round_no)
);
CREATE TABLE IF NOT EXISTS race_lab.result (
    raced_on date REFERENCES race_lab.event, driver text, team text NOT NULL,
    grid int NOT NULL CHECK(grid>=0), qualifying int, finish int NOT NULL CHECK(finish>0),
    status text NOT NULL, PRIMARY KEY (raced_on, driver), UNIQUE(raced_on,finish)
);
CREATE TABLE IF NOT EXISTS race_lab.forecast (
    raced_on date, driver text, baseline int NOT NULL, form int NOT NULL,
    model int NOT NULL, adaptive int NOT NULL, weight real NOT NULL,
    podium real NOT NULL CHECK(podium BETWEEN 0 AND 1), lo int NOT NULL, hi int NOT NULL,
    PRIMARY KEY(raced_on, driver), FOREIGN KEY(raced_on, driver) REFERENCES race_lab.result,
    CHECK(lo<=hi), UNIQUE(raced_on,model)
);
CREATE OR REPLACE VIEW race_lab.errors AS
SELECT season, round_no, circuit, wet, f.*, team, finish, status,
       abs(model-finish) AS error, abs(baseline-finish) AS grid_error,
       abs(adaptive-finish) AS adaptive_error,
       power(podium-(finish<=3)::integer, 2) AS brier
FROM race_lab.forecast f JOIN race_lab.result USING(raced_on,driver)
JOIN race_lab.event USING(raced_on);
CREATE OR REPLACE VIEW race_lab.form_guide AS
WITH starts AS (
    SELECT season, team, raced_on, avg(finish) AS team_finish,
           avg(grid_error-error) AS advantage
    FROM race_lab.errors GROUP BY season, team, raced_on
)
SELECT *, avg(team_finish) OVER (PARTITION BY team ORDER BY raced_on
    ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING) AS prior_six_evaluated,
    dense_rank() OVER (PARTITION BY raced_on ORDER BY team_finish) AS team_rank
FROM starts;
CREATE OR REPLACE VIEW race_lab.scorecard AS
WITH races AS (
    SELECT season, raced_on, avg(error) AS mae, avg(grid_error) AS grid_mae,
           avg(adaptive_error) AS adaptive_mae, avg(brier) AS podium_brier
    FROM race_lab.errors GROUP BY season, raced_on
)
SELECT season, count(*) AS races, avg(mae) AS mae, avg(grid_mae) AS grid_mae,
       avg(adaptive_mae) AS adaptive_mae, count(*) FILTER (WHERE mae<grid_mae) AS wins,
       avg(podium_brier) AS race_mean_brier
FROM races GROUP BY ROLLUP(season);
