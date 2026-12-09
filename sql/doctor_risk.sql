SELECT 
    doctor_id,
    COUNT(visit_id)                              AS total_visits,
    SUM(CASE WHEN risk_score = 'High' 
        THEN 1 ELSE 0 END)                       AS high_risk_cases,
    ROUND(
        100.0 * SUM(CASE WHEN risk_score = 'High' 
        THEN 1 ELSE 0 END) / COUNT(visit_id), 1) AS high_risk_pct
FROM visits
GROUP BY doctor_id
ORDER BY high_risk_cases DESC
LIMIT 10;
