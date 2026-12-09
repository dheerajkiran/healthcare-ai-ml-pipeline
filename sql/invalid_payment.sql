SELECT 
    COUNT(CASE WHEN payment_days < 0   THEN 1 END) AS negative_days,
    COUNT(CASE WHEN payment_days > 365 THEN 1 END) AS over_1_year,
    COUNT(CASE WHEN payment_days IS NULL THEN 1 END) AS nulls,
    MIN(payment_days)                               AS min_days,
    MAX(payment_days)                               AS max_days
FROM billing;
