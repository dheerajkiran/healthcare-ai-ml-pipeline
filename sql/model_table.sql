SELECT
    -- Patient features
    p.patient_id,
    p.age,
    p.gender,
    p.city,
    p.insurance_provider,
    p.chronic_flag,
    p.registration_date,

    -- Visit features
    v.visit_id,
    v.visit_date,
    v.department,
    v.visit_type,
    v.length_of_stay_hours,
    v.risk_score,
    v.doctor_id,

    -- Billing features
    b.bill_id,
    b.billed_amount,
    b.approved_amount,
    b.claim_status,
    b.payment_days,
    b.billing_date

FROM visits v
JOIN patients p ON v.patient_id = p.patient_id
JOIN billing  b ON v.visit_id   = b.visit_id
ORDER BY v.visit_date;
