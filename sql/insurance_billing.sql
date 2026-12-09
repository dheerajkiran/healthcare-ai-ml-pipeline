SELECT 
    p.insurance_provider,
    COUNT(b.bill_id)                         AS total_claims,
    ROUND(SUM(b.billed_amount), 0)           AS total_billed,
    ROUND(AVG(b.billed_amount), 0)           AS avg_billed,
    ROUND(SUM(b.approved_amount), 0)         AS total_approved,
    SUM(CASE WHEN b.claim_status = 'Paid'     
        THEN 1 ELSE 0 END)                   AS paid,
    SUM(CASE WHEN b.claim_status = 'Pending'  
        THEN 1 ELSE 0 END)                   AS pending,
    SUM(CASE WHEN b.claim_status = 'Rejected' 
        THEN 1 ELSE 0 END)                   AS rejected
FROM billing b
JOIN visits  v ON b.visit_id   = v.visit_id
JOIN patients p ON v.patient_id = p.patient_id
GROUP BY p.insurance_provider
ORDER BY total_billed DESC;
