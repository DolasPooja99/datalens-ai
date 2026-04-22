-- Monthly business KPIs across all orders.

SELECT
    order_month,
    order_year,
    order_month_num,
    COUNT(*)                                            AS total_orders,
    COUNT(DISTINCT customer_id)                         AS unique_customers,
    SUM(quantity)                                       AS total_units_sold,
    ROUND(SUM(gross_revenue), 2)                        AS gross_revenue,
    ROUND(SUM(discount_amount), 2)                      AS total_discounts,
    ROUND(SUM(revenue), 2)                              AS net_revenue,
    ROUND(AVG(revenue), 2)                              AS avg_order_value,
    SUM(is_completed)                                   AS completed_orders,
    SUM(is_lost)                                        AS lost_orders,
    ROUND(SUM(is_completed) * 100.0 / COUNT(*), 2)      AS completion_rate_pct,
    ROUND(SUM(is_lost) * 100.0 / COUNT(*), 2)           AS loss_rate_pct
FROM {{ ref('stg_orders') }}
GROUP BY order_month, order_year, order_month_num
ORDER BY order_month
