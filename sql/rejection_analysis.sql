SELECT 
    p.insurance_provider,
    COUNT(b.bill_id)                              AS total_claims,
    SUM(CASE WHEN b.claim_status = 'Rejected' 
        THEN 1 ELSE 0 END)                        AS rejected_claims,
    ROUND(
        100.0 * SUM(CASE WHEN b.claim_status = 'Rejected' 
        THEN 1 ELSE 0 END) / COUNT(b.bill_id), 1) AS rejection_rate_pct
FROM billing b
JOIN visits   v ON b.visit_id   = v.visit_id
JOIN patients p ON v.patient_id = p.patient_id
GROUP BY p.insurance_provider
ORDER BY rejection_rate_pct DESC;
