SELECT COUNT(*) AS orphan_visits
FROM visits v
LEFT JOIN patients p ON v.patient_id = p.patient_id
WHERE p.patient_id IS NULL;
