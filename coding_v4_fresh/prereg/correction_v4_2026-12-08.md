# Correction to the v4 pre-registration (filed 2026-12-08, after all runs)

This is a factual correction of a description in `preregistration_v4.md`. It changes no part of the protocol, the
analysis or any reported number. The frozen pre-registration is left unchanged; its hashes in `hashes_v4.txt` still hold.

**Statement corrected (Sec. 2, "Pool").** The pool (LiveCodeBench problems with contest date >= 2024-10-01) is described
as released "after the public release of Qwen2.5-Coder-Instruct (Sept 2024)". This holds for Qwen2.5-Coder-7B-Instruct
(published September 2024). Qwen2.5-Coder-14B-Instruct and Qwen2.5-Coder-32B-Instruct were published in November 2024
(Hugging Face repositories created 2024-11-06). 61 of the 339 pool problems (42 SEARCH, 19 FRESH) have contest dates
between 2024-10-05 and 2024-11-02, before the 14B and 32B weights existed. They could therefore be in those models'
training data. The undocumented training cut-off was already disclosed in Sec. 9.

**Exploratory check (not pre-registered).** Restricting the arm-2 certificate to the 192 SEARCH problems dated 2024-11-06
or later leaves every verdict unchanged: all 8 runs that certify on the full SEARCH split still certify (n01 = 0 in every
run), and coder-32b_s1 still does not.

Found by the internal review of 2026-12-08 (`docs/reviews/internal_review_v4.md`).
