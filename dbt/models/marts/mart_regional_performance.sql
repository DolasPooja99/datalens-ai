-- Revenue, volume, and order status breakdown by region and category.

SELECT
    region,
    category,
    COUNT(*)                                        AS order_count,
    SUM(quantity)                                   AS total_units,
    ROUND(SUM(revenue), 2)                          AS total_revenue,
    ROUND(AVG(revenue), 2)                          AS avg_order_value,
    ROUND(AVG(unit_price), 2)                       AS avg_unit_price,
    ROUND(AVG(discount) * 100, 2)                   AS avg_discount_pct,
    SUM(is_completed)                               AS completed,
    SUM(is_lost)                                    AS lost,
    ROUND(SUM(is_lost) * 100.0 / COUNT(*), 2)       AS lost_rate_pct
FROM {{ ref('stg_orders') }}
GROUP BY region, category
ORDER BY region, total_revenue DESC
