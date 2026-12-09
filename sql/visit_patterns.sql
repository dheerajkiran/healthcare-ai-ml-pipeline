SELECT 
    visit_frequency_bucket,
    COUNT(patient_id) AS num_patients
FROM (
    SELECT 
        patient_id,
        COUNT(visit_id) AS visit_count,
        CASE 
            WHEN COUNT(visit_id) = 1     THEN '1 visit'
            WHEN COUNT(visit_id) BETWEEN 2 AND 3 THEN '2-3 visits'
            WHEN COUNT(visit_id) BETWEEN 4 AND 5 THEN '4-5 visits'
            ELSE '6+ visits'
        END AS visit_frequency_bucket
    FROM visits
    GROUP BY patient_id
)
GROUP BY visit_frequency_bucket
ORDER BY num_patients DESC;
