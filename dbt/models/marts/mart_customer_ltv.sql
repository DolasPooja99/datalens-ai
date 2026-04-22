-- Customer lifetime value and behaviour metrics.
-- Each row is one customer with their full purchase history summarised.

SELECT
    customer_id,
    COUNT(DISTINCT order_id)                            AS total_orders,
    SUM(quantity)                                       AS total_units_bought,
    ROUND(SUM(revenue), 2)                              AS lifetime_value,
    ROUND(AVG(revenue), 2)                              AS avg_order_value,
    ROUND(MAX(revenue), 2)                              AS max_order_value,
    ROUND(AVG(discount) * 100, 2)                       AS avg_discount_pct,
    MIN(order_date)                                     AS first_order_date,
    MAX(order_date)                                     AS last_order_date,
    DATEDIFF('day', MIN(order_date), MAX(order_date))   AS customer_lifespan_days,
    SUM(is_completed)                                   AS completed_orders,
    SUM(is_lost)                                        AS lost_orders,
    -- RFM-style segment based on lifetime value quartile
    CASE
        WHEN SUM(revenue) >= PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY SUM(revenue))
             OVER ()                                    THEN 'High Value'
        WHEN SUM(revenue) >= PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY SUM(revenue))
             OVER ()                                    THEN 'Mid Value'
        WHEN SUM(revenue) >= PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY SUM(revenue))
             OVER ()                                    THEN 'Low Value'
        ELSE 'At Risk'
    END                                                 AS value_segment
FROM {{ ref('stg_orders') }}
GROUP BY customer_id
ORDER BY lifetime_value DESC
