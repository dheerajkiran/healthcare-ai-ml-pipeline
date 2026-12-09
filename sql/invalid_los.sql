SELECT 
    COUNT(CASE WHEN length_of_stay_hours <= 0  THEN 1 END) AS zero_or_negative,
    COUNT(CASE WHEN length_of_stay_hours > 720 THEN 1 END) AS over_30_days,
    MIN(length_of_stay_hours)                              AS min_los,
    MAX(length_of_stay_hours)                             AS max_los,
    ROUND(AVG(length_of_stay_hours), 2)                   AS avg_los
FROM visits;
