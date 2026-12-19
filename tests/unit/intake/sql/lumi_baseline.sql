/* Made up for the tests: the parts of the real baseline query that the code relies on. The real one is kept
   outside the repository (LDR-0059). */
bl_params AS (
  SELECT 1 AS example_months
),

bl_base AS (
  SELECT case_no, cm15
  FROM base_cases
  WHERE cm15 IS NOT NULL
),

baseline AS (
  SELECT
    b.case_no,
    TO_JSON_STRING(STRUCT(ARRAY_AGG(STRUCT(
      account_ref, is_case_account, product, co_brand_partner, business_unit, account_type, status_at_case, opened_month, card_replaced_month, holder, card_role, role_detail, market
    ) ORDER BY ref_no) AS accounts)) AS llm_context,
    ARRAY_AGG(STRUCT(account_ref, rel_id, a.cm15) ORDER BY ref_no) AS ref_map,
    COUNT(*) AS n_accounts
  FROM bl_base b
  JOIN `example-project.sample.accounts` a ON a.cm15 = b.cm15
  GROUP BY b.case_no
)
