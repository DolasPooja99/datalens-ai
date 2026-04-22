-- Staging layer: cast types, derive helper columns, filter invalid rows.
-- All downstream marts reference this view, never the raw orders table.

WITH source AS (
    SELECT * FROM orders
),

cleaned AS (
    SELECT
        order_id,
        order_date::DATE                                        AS order_date,
        customer_id,
        TRIM(product_name)                                      AS product_name,
        TRIM(category)                                          AS category,
        quantity::INTEGER                                       AS quantity,
        ROUND(unit_price::DOUBLE, 2)                           AS unit_price,
        COALESCE(ROUND(discount::DOUBLE, 4), 0.0)             AS discount,
        ROUND(
            COALESCE(
                revenue,
                quantity * unit_price * (1 - COALESCE(discount, 0))
            )::DOUBLE, 2
        )                                                       AS revenue,
        TRIM(region)                                            AS region,
        TRIM(status)                                            AS status,

        -- Derived columns
        DATE_TRUNC('month', order_date::DATE)                  AS order_month,
        EXTRACT(year  FROM order_date::DATE)::INTEGER          AS order_year,
        EXTRACT(month FROM order_date::DATE)::INTEGER          AS order_month_num,
        EXTRACT(dow   FROM order_date::DATE)::INTEGER          AS order_dow,
        ROUND(quantity * unit_price::DOUBLE, 2)                AS gross_revenue,
        ROUND(quantity * unit_price * COALESCE(discount, 0), 2) AS discount_amount,
        CASE
            WHEN status = 'Completed'  THEN 1 ELSE 0
        END                                                     AS is_completed,
        CASE
            WHEN status IN ('Returned', 'Cancelled') THEN 1 ELSE 0
        END                                                     AS is_lost

    FROM source
    WHERE order_id   IS NOT NULL
      AND order_date IS NOT NULL
      AND quantity    > 0
      AND unit_price  > 0
)

SELECT * FROM cleaned
