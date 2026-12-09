SELECT 
    department,
    SUM(CASE WHEN risk_score = 'Low'    THEN 1 ELSE 0 END) AS low,
    SUM(CASE WHEN risk_score = 'Medium' THEN 1 ELSE 0 END) AS medium,
    SUM(CASE WHEN risk_score = 'High'   THEN 1 ELSE 0 END) AS high,
    COUNT(*) AS total
FROM visits
GROUP BY department
ORDER BY high DESC;
