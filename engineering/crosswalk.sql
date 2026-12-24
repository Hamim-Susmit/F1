-- Preserve the source row even where no unambiguous Jolpica counterpart exists.
CREATE VIEW IF NOT EXISTS historical_entry AS
WITH starts AS (
 SELECT raceId, year, round, driverId, driverNumber, constructorId, sharedCar,
        positionDisplayOrder, 'R' AS kind FROM races_race_results
 UNION ALL
 SELECT raceId, year, round, driverId, driverNumber, constructorId, sharedCar,
        positionDisplayOrder, 'SR' AS kind FROM races_sprint_race_results
), mapping AS (
 SELECT y.year, r.number, s.type, c.reference AS circuit_ref, r.date, s.api_id AS session_ref,
        re.car_number, d.date_of_birth, d.reference AS driver_ref, t.reference AS team_ref
 FROM formula_one_season y JOIN formula_one_round r ON r.season_id=y.id
 JOIN formula_one_circuit c ON c.id=r.circuit_id
 JOIN formula_one_session s ON s.round_id=r.id AND s.type IN ('R','SR')
 JOIN formula_one_roundentry re ON re.round_id=r.id
 JOIN formula_one_teamdriver td ON td.id=re.team_driver_id
 JOIN formula_one_driver d ON d.id=td.driver_id
 JOIN formula_one_team t ON t.id=td.team_id
 WHERE r.is_cancelled='f' AND s.is_cancelled='f'
), candidates AS (
 SELECT a.year, a.round, a.kind, a.raceId, a.positionDisplayOrder AS source_row,
        a.driverId, a.driverNumber, a.constructorId, a.sharedCar, e.circuitLayoutId,
        m.session_ref, m.driver_ref, m.team_ref, m.circuit_ref,
        count(m.session_ref) OVER w AS matches, row_number() OVER w AS pick
 FROM starts a JOIN races e ON a.raceId=e.id JOIN drivers d ON d.id=a.driverId
 LEFT JOIN mapping m ON m.year=a.year AND m.number=a.round AND m.type=a.kind
    AND abs(julianday(m.date)-julianday(e.date))<=1 AND m.car_number=a.driverNumber
    AND m.date_of_birth=d.dateOfBirth AND d.dateOfBirth!='' AND a.driverNumber!=''
 WINDOW w AS (PARTITION BY a.raceId,a.kind,a.positionDisplayOrder)
)
SELECT year,round,kind,raceId,source_row,driverId,driverNumber,constructorId,sharedCar,circuitLayoutId,
       CASE WHEN matches=1 THEN session_ref END AS session_ref,
       CASE WHEN matches=1 THEN driver_ref END AS driver_ref,
       CASE WHEN matches=1 THEN team_ref END AS team_ref,
       CASE WHEN matches=1 THEN circuit_ref END AS circuit_ref,
       CASE matches WHEN 1 THEN 'linked' WHEN 0 THEN 'unresolved' ELSE 'ambiguous' END AS state
FROM candidates WHERE pick=1;
