-- Monthly revenue, volume, and return rate per product category.

SELECT
    category,
    order_month,
    COUNT(*)                                        AS order_count,
    SUM(quantity)                                   AS total_units,
    ROUND(SUM(revenue), 2)                          AS total_revenue,
    ROUND(AVG(revenue), 2)                          AS avg_order_value,
    ROUND(AVG(discount) * 100, 2)                   AS avg_discount_pct,
    ROUND(SUM(discount_amount), 2)                  AS total_discount_given,
    SUM(is_lost)                                    AS lost_orders,
    ROUND(SUM(is_lost) * 100.0 / COUNT(*), 2)       AS lost_rate_pct
FROM {{ ref('stg_orders') }}
GROUP BY category, order_month
ORDER BY category, order_month
