/* Made up for the tests: the parts of the real case query that the code relies on. The real one is kept
   outside the repository (LDR-0059). */
WITH base_cases AS (
SELECT
*
FROM `example-project.sample.cases`
WHERE mkt_cd = 'US'
AND DATE(orig_rslv_ts) BETWEEN @start_date AND @end_date
)

SELECT
case_no,
ANY_VALUE(latest_rslv_optn) AS latest_rslv_optn,
ANY_VALUE(discrimination_type) AS discrimination_type,
ANY_VALUE(orig_rslv_ts) AS orig_rslv_ts,
ANY_VALUE(reg_sta) AS reg_sta,
ANY_VALUE(prim_ctgy) AS prim_ctgy,
ANY_VALUE(prim_subctgy) AS prim_subctgy,
ANY_VALUE(cqat_flag) AS cqat_flag,
ANY_VALUE(pie_flag) AS pie_flag,
ANY_VALUE(creat_opr_id) AS creat_opr_id,
ANY_VALUE(cm11) AS cm11,
ANY_VALUE(cm15) AS cm15,
ANY_VALUE(case_note) AS case_note,
ANY_VALUE(case_ds) AS case_ds,
ANY_VALUE(ccp_note) AS ccp_note,
ANY_VALUE(pend_resp_note) AS pend_resp_note,
ANY_VALUE(req_note) AS req_note,
ANY_VALUE(pend_req_note) AS pend_req_note,
ANY_VALUE(latest_rslv_note) AS latest_rslv_note,
ANY_VALUE(rcpt_ts) AS rcpt_ts,
ANY_VALUE(emp_ntwk_id) AS emp_ntwk_id,
ANY_VALUE(potl_defect_flag) AS potl_defect_flag,
ANY_VALUE(err_type) AS err_type,
ANY_VALUE(err_sub_type) AS err_sub_type,
ANY_VALUE(case_type) AS case_type,
ANY_VALUE(intrct_ids) AS intrct_ids,
ANY_VALUE(doc_id) AS doc_id,
ANY_VALUE(exact_match_flag) AS exact_match_flag,
ANY_VALUE(msg_tx2) AS msg_tx2
FROM base_cases
GROUP BY case_no;
