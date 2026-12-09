SELECT 
    p.insurance_provider,
    ROUND(SUM(b.billed_amount), 0)                AS total_billed,
    ROUND(SUM(b.approved_amount), 0)              AS total_approved,
    ROUND(
        100.0 * SUM(b.approved_amount) / 
        SUM(b.billed_amount), 1)                  AS realization_rate_pct
FROM billing b
JOIN visits   v ON b.visit_id   = v.visit_id
JOIN patients p ON v.patient_id = p.patient_id
WHERE b.approved_amount IS NOT NULL
GROUP BY p.insurance_provider
ORDER BY realization_rate_pct DESC;
