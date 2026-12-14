# How this system is evaluated

Four numbers describe an answer's quality here. One of them fails the build; three are recorded and watched. This explains what each measures, how it is computed, and why they are treated differently.

The golden set is `eval/golden_qa.json`: 45 hand-written cases, 38 answerable and 7 that must be declined. Each answerable case carries the question, a reference answer, and the source document the answer should cite.

The set can grow from real use. Thumbs-down feedback is scored in Langfuse; the owner reviews those traces, adds the useful ones to a `feedback-candidates` dataset with a hand-written expected answer, and `scripts/export_feedback_cases.py` turns them into candidates in the same format. Nothing is added to the golden set automatically: a person reads each candidate and merges it by hand, so the reference answers stay human-written.

## `grounded` — the one that gates the build

This is not a DeepEval metric. It is a boolean the pipeline produces, and it is the only signal that can fail CI. Two independent checks must pass.

**Before generation — `grounding_gate`.** Did retrieval find anything relevant? The best rerank score is compared against `GROUNDING_GATE_THRESHOLD`. If nothing clears it the query is declined immediately, which also skips the cost of generation.

**After generation — `grounding_check`.** Two paths:

- *Deterministic.* If the generator emitted `INSUFFICIENT_CONTEXT`, decline. No model call.
- *Judged.* Otherwise an LLM is asked whether every factual claim in the draft follows from the retrieved chunks. This path is **fail-closed**: an exception, a timeout or an unparseable verdict all resolve to not-grounded, never to grounded. The verdict must be exactly `GROUNDED` on the first line (ignoring case, surrounding whitespace and a trailing period). An earlier version accepted any reply that *started* with the word, so "Grounded? No, the cap is not stated." counted as grounded; a reader of the write-up spotted it, and unit tests now pin both the exact match and the end-to-end decline.

`grounded=True` means the system retrieved something relevant, answered from it, and verified the answer against it. `grounded=False` means the user sees a decline rather than an answer.

The hard gates in CI are: an answerable case must be grounded **and** cite its expected source document; a decline case must not be grounded.

## Faithfulness — did the answer invent anything?

Takes the generated answer and the retrieved context. DeepEval's metric makes three LLM passes:

1. **Extract truths from the context** — the facts inferable from the retrieved chunks.
2. **Extract claims from the answer** — the answer decomposed into atomic assertions.
3. **Judge each claim** — `yes` (agrees with the context), `no` (contradicts it), or `borderline`.

```
score = passing claims / total claims
```

We set `penalize_ambiguous_claims=True`, so only `yes` passes. The default also passes `borderline`, which means an unsupported-but-not-contradicting claim would count as faithful. In a regulatory domain that is the failure worth catching: "the documents do not say this, but it sounds right" is precisely what a lender must not act on.

**We skip pass 1.** In DeepEval, claims are verified against the *extracted truths*, not the original chunks:

```python
retrieval_context="\n\n".join(self.truths)   # deepeval/metrics/faithfulness/faithfulness.py
```

Pass 1 is a summary, and a summary drops detail: the judge then marks a claim unsupported because its sentence was left out of the summary, not out of the context. [`eval/faithfulness.py`](../eval/faithfulness.py) makes the retrieved chunks themselves the truths, so every claim is checked against the text the generator was given. The verdict pass, the strict scoring and the judge model are DeepEval's, unchanged. Why, and what it changed: [Faithfulness was checking a summary](#faithfulness-was-checking-a-summary-of-the-context--fixed).

The report also counts **answers with an unsupported claim**. One invented sentence among eight true ones still scores 0.88, above the threshold; the count is what shows it.

## Contextual Precision — are the best chunks ranked first?

The only metric that needs the reference answer. For each retrieved chunk, in rank order, the judge is asked whether that chunk was useful in arriving at the expected answer. Then:

```
precision@k = (relevant chunks so far) / k        for each relevant chunk at rank k
score       = Σ precision@k / (total relevant chunks)
```

Five chunks, relevant at positions 1, 3 and 4:

| k | relevant | running count | precision@k |
| --- | --- | --- | --- |
| 1 | yes | 1 | 1/1 = 1.00 |
| 2 | no | — | — |
| 3 | yes | 2 | 2/3 = 0.67 |
| 4 | yes | 3 | 3/4 = 0.75 |
| 5 | no | — | — |

score = (1.00 + 0.67 + 0.75) / 3 = **0.81**

The same three chunks at positions 1, 2 and 3 score **1.00**. The metric is about ordering alone — it says nothing about how much irrelevant material came along.

## Contextual Relevancy — how much of the context was noise?

Each retrieved chunk is split into statements, and each statement is judged relevant to the **question** (not to the answer).

```
score = relevant statements / total statements
```

Being a ratio is what makes this metric behave unlike the others. Retrieving the perfect chunk alongside four neighbouring provisions still scores poorly, because the denominator grew. It is why better chunk boundaries left it unmoved while trimming the number of retrieved chunks improved it sharply: the fix has to shrink the denominator.

## What each one can and cannot see

| Metric | Catches | Blind to |
| --- | --- | --- |
| Faithfulness | The answer asserting things the sources do not support | Retrieving the wrong sources and summarising them accurately |
| Contextual Precision | Relevant chunks buried below irrelevant ones | Returning five chunks where one would do |
| Contextual Relevancy | Context padded with unrelated material | Whether the answer used any of it correctly |
| `grounded` | Answering a question the corpus cannot support | Anything about answer quality |

Faithfulness and Relevancy sit at opposite ends of the pipeline — one judges generation given the context, the other judges retrieval regardless of the answer. A case can score 1.00 on the first and 0.29 on the second.

## Why only one of them gates CI

`grounded` is computed from deterministic pipeline state: a score comparison and a string check. Re-running it gives the same answer.

The other three are LLM judgements, and their instability is measured rather than assumed. Across runs of identical code against an identical index, Faithfulness has come back with anywhere from 6 to 11 of 18 cases below threshold. A build that fails on that would fail at random, and a CI signal that fails at random is one people learn to ignore.

So they are recorded instead. Every run publishes a per-case table to the GitHub Actions job summary, with the count below threshold and the mean per metric. The **means** are the trustworthy part — they have moved consistently while the case counts swing.

A `NonAdvice` metric was tried and removed. It scored 0.0 on accurate restatements of SBA policy, which is what this system exists to produce; it is built for chatbots dispensing personal advice, not for explaining what a regulation permits.

## Running it

```bash
pytest eval/                          # golden set + judge checks: needs AWS credentials, ~12 minutes, real Bedrock spend
pytest eval/test_judge_cases.py       # grounding-judge cases only, ~15 seconds
pytest eval/test_faithfulness_judge.py   # Faithfulness-judge checks only, ~35 seconds
```

The table prints to the terminal afterwards. `EVAL_JUDGE_MODEL_ID` overrides the judge model if you want to trade cost against the occasional malformed verdict.

## Correctness and Recall — added, and what the judge's reasons showed

Faithfulness asks whether an answer is supported by what was retrieved, so a wrong page copied faithfully scores well. Two metrics now use the `reference_answer` every golden case already carries:

- **Correctness** (DeepEval `GEval`) compares the answer with the reference by fixed steps: a contradicted figure or condition is penalised heavily, an omitted figure, threshold or exception is penalised, extra detail is allowed if it does not contradict, and wording does not matter.
- **Contextual Recall** asks whether the retrieved text supports every sentence of the reference answer.

The eval also keeps the judge's reason for every score (`EVAL_REPORT_JSON=<path>`), so a low score can be traced to a cause instead of guessed at.

First run (45 cases, every hard gate passed):

| Metric | Below 0.7 | Mean |
| --- | --- | --- |
| Correctness | 9 of 38 | 0.782 |
| Contextual Recall | 0 of 38 | 1.000 |

**Recall is at its ceiling.** The reference answers were written from the same passages the system retrieves, so it confirms retrieval finds the text an answer needs but cannot separate good retrieval from better. It stays as a regression check.

**What the reasons showed for Faithfulness.** SOP and CFR answers score lowest on Faithfulness (means 0.68 and 0.63) while fee-notice answers score 1.00. For four of the lowest, the retrieved text was fetched again and searched for what the judge said was missing:

| Case | Score | Judge said the context lacks | In the retrieved text? |
| --- | --- | --- | --- |
| `sop-01` | 0.33 | a definition of total project costs; lines of credit; "generating revenue" | All three, verbatim |
| `cfr-01` | 0.43 | "clear line of fracture"; rebutting an aggregation | Both, verbatim |
| `sop-09` | 0.50 | the ratios listed in the answer | Current Ratio, Debt/Tangible Net Worth, inventory/receivables/payables turnover, industry comparison, verbatim |
| `mt-02` | 0.00 | that 0.25% is an *upfront* fee | No: the chunk carries the 0.25% line without its "Upfront Fee" heading |

Three of the four are judge errors on long contexts (6,700–10,700 characters), the same failure recorded earlier when the judge dropped a verbatim clause. The fourth is real, and it is a chunking defect, not a generation one. So the low SOP and CFR Faithfulness is mostly the instrument, and the generator prompt should not be changed on its evidence.

**What the reasons showed for Correctness.** The nine weak cases split three ways:

- *The answer drops an exception or condition* (writer): `mt-03` omits "does not apply to MARC loans"; `notice-09` omits "owned and controlled by a veteran or spouse of a veteran" and the documentation requirement; `notice-10` narrows the 13–24 month band to the 18 months asked about.
- *The answer states a condition wrongly* (writer): `sop-05` gives a broader life-insurance condition than the source (Faithfulness flagged it too); `notice-08` words the FY 2026 reference confusingly.
- *The judge penalised correct extra detail* (rubric): `cfr-06`, `sop-03`, `sop-06`, `sop-07` add conditions that are in the sources, which the steps say to allow.

Next, each as its own measured change: tell the generator to state every exception and condition the context attaches to a rule; tighten the Correctness steps so correct extra detail from the sources is not penalised; and fix the fee-notice chunking that loses the "Upfront Fee" heading.

## Fee-notice headings nested — measured, adopted

`mt-02` ("And for a short-term loan?") scored Faithfulness 0.00 on a correct answer: the chunk holding the 0.25% rule was headed only "For loans with a maturity of 12 months or less (Short-term loans):", so nothing in it said which fee the rate set. A PDF carries no heading levels, so the loader made every detected heading a peer, and that clause closed "SBA Guaranty Fee (Upfront Fee):" above it.

The loader now nests a heading that starts "For" and ends with a colon under the heading above it, so the chunk is labelled `SBA Guaranty Fee (Upfront Fee): > For loans with a maturity of 12 months or less (Short-term loans):`. Three kinds of line stopped being taken for headings, because each replaced the real fee heading and broke the nesting: memo fields ("TO:", "SUBJECT:"), lines that start lower-case ("unguaranteed portions, will be:"), and colon-less lines cut at a comma ("Except for Export Working Capital Program (EWCP) loans, Working Capital Program"). The SOP and CFR chunk exactly as before.

| | Before | After |
| --- | --- | --- |
| `mt-02` Faithfulness | 0.00 | 1.00 |
| Hard gates | 45 of 45 | 45 of 45 |
| Faithfulness below 0.7 / mean | 15 of 38 / 0.766 | 16 of 38 / 0.772 |
| Contextual Precision below 0.7 / mean | 1 of 37 / 0.980 | 2 of 37 / 0.966 |
| Contextual Relevancy below 0.7 / mean | 16 of 38 / 0.679 | 16 of 38 / 0.686 |

A targeted fix: the one case moves, the totals stay within run-to-run noise.

**One rule per chunk — tried, not adopted.** The same change also stopped small sections from being packed together across top-level headings, so each fee rule got its own chunk (12 chunks became 18). Fee-notice relevancy rose from 0.54 to 0.67 and the Relevancy count fell from 16 to 12 of 36, but two hard gates failed: `notice-04` and `mt-03`, both about the 0% manufacturer fee. With smaller chunks, the manufacturer rule scored 0.793 against an SOP chunk at 0.820 that mentions "Upfront Fee relief for manufacturers" without the rate; the cross-source cutoff keeps a second document only at 98% of the top score (0.804), so the answer was dropped and both cases declined. Without the packing change both pass again. Retrying it needs that cutoff relaxed and measured first.

## Faithfulness was checking a summary of the context — fixed

Faithfulness was the weakest tracked score: 15 to 17 of 38 answers below 0.7 across runs. The judge's reasons pointed at the long SOP and CFR contexts, so the 15 weakest answers were run again with every claim's verdict saved, and each of the 38 claims the judge rejected was checked against the chunks the answer was written from: the claim's key phrases were searched for in all 38, and the surrounding sentences were read in full for 17 of them. The check was done with Claude Code in this repo, not by a separate reviewer:

| What the check found | Claims |
| --- | --- |
| The claim is in the retrieved text, often verbatim; the judge was wrong | 30 |
| Arguable: a narrow scope reading, or a caveat left out (completeness, which Correctness measures) | 6 |
| Not supported | 2 |

Some of the 30: `sop-13` was told the context allows nothing past 25 years, against *"must not exceed 25 years, unless a portion of the loan is used for construction or renovation"*; `cfr-01` was told "common investments" and "a clear line of fracture" are absent, and both are there word for word; `cfr-03` was told the context does not mention one concern "furnishing … contracts, financial or technical assistance" to another, which it does.

**The cause is the method, not the model.** DeepEval's FaithfulnessMetric has the judge extract "truths" from the context first, then judges each claim against those truths, never against the chunks (`retrieval_context="\n\n".join(self.truths)`). The truths are a summary, so a claim whose sentence the summary dropped reads as unsupported. Three ways to fix it were measured on the same 15 answers, against that text check:

| Judge | Agrees with the text check | Extra cost per CI run |
| --- | --- | --- |
| Haiku 4.5, strict, against the extracted truths (before) | 2 of 14 | – |
| Sonnet 4.6, strict, against the extracted truths | 8 of 14 | about $0.50 |
| Haiku 4.5, `borderline` counted as passing | 12 of 14 | $0 |
| Haiku 4.5, strict, against the retrieved chunks | 14 of 15 at 1.0, every accepted claim matching the text check | $0 |

(`sop-05` is left out of the first three rows as arguable.) Sonnet made the same kind of mistake, including the `cfr-03` one, which is what pointed at the method. Counting `borderline` as passing raises the score but drops the strict rule this metric was set up with, and the one wrong answer in the set (`sop-10`) passed that way too.

**Adopted:** [`eval/faithfulness.py`](../eval/faithfulness.py) makes the retrieved chunks themselves the truths. The verdict step, the strict scoring and the Haiku judge are DeepEval's, unchanged. Two additions keep it honest:

- **Known-answer checks, which gate the build** ([`eval/test_faithfulness_judge.py`](../eval/test_faithfulness_judge.py)). Six of the answers whose claims were all confirmed in the retrieved text, stored with their chunks in `faithfulness_cases.json`, must come back with no unsupported claim; the same six with one false sentence appended ("Veteran-owned businesses pay no annual service fee on short-term loans", "Real estate loans may have a maturity of up to 30 years without any construction component") must each be flagged. The first catches a judge that rejects text the context contains; the second, a judge that has stopped checking. 12 of 12 passed on two separate runs. A first version also used `sop-05`, one of the arguable answers above (it says "SBA loans" where the source speaks of 7(a) and 504 loans); the judge accepted it locally and rejected it in CI, so it was replaced with `cfr-03`, whose claims are in its chunks verbatim. Only answers checked as clearly supported belong in these checks.
- **A count of answers with any unsupported claim.** One false sentence among eight true ones scores 0.88, above the threshold, so the report now counts such answers on their own line.

Full run with the fix (45 cases, the same pipeline):

| | Before (#34 on `main`) | After |
| --- | --- | --- |
| Hard gates | 45 of 45 | 45 of 45 |
| Judge checks | 13 of 13 | 25 of 25 |
| Faithfulness below 0.7 / mean | 16 of 38 / 0.776 | 0 of 38 / 0.990 |
| Answers with an unsupported claim | – | 2 of 38 |
| Contextual Precision below 0.7 / mean | 2 of 37 / 0.966 | 2 of 37 / 0.966 |
| Contextual Relevancy below 0.7 / mean | 16 of 38 / 0.686 | 16 of 38 / 0.687 |
| Contextual Recall below 0.7 / mean | 0 of 38 / 1.000 | 0 of 38 / 1.000 |
| Correctness below 0.7 / mean | 9 of 38 / 0.784 | 8 of 38 / 0.789 |

The table's After column is a local run with DeepEval 4.2.5. The PR's CI run, with DeepEval 4.3.7, gave 1 of 38 below 0.7 (mean 0.979) and flagged 3 answers (`cfr-05`, `sop-04`, `sop-05`) where the local run flagged 2 (`sop-04`, `sop-06`); the difference comes from the DeepEval version change and the judge's run-to-run spread, and the two cannot be separated from these runs. DeepEval is now pinned to 4.3.7. Only Faithfulness moves, as it should: the answers did not change, the measurement did. The answers flagged in both runs are real overstatements. In the local run, `sop-04` says Form 1050 is required for every SBA loan, where the source exempts SBA Express, Export Express and 7(a) Small Loans; `sop-06` says accrued standby interest is "added to the standby debt", where the source says the principal. Both are the writer stating a rule more broadly than its source, the same pattern Correctness shows, and the next change targets it.

## Feature ablation — what each part is worth

Hybrid search and the reranker were in the first baseline, so the change-by-change history below never measured them. This does: start from the full pipeline and switch exactly one feature off, then re-run everything. All five runs used the same day, the same index and the same judge (Haiku 4.5 at temperature 0).

- `EVAL_ABLATION=<name> pytest eval/test_golden_qa.py` runs the full eval with one feature off ([eval/ablation.py](../eval/ablation.py)). The switches are patches applied for the eval session only; production code is unchanged and an unset variable patches nothing.
- `python -m eval.retrieval_metrics --all` ([eval/retrieval_metrics.py](../eval/retrieval_metrics.py)) runs retrieval alone for every configuration and reports hit rate, top-1 document, MRR, chunks kept and how many off-topic questions pass the gate. It makes only embedding and rerank calls.

| Feature removed | Hard gates | Hit rate | Top-1 doc | MRR | Chunks | Faithfulness | Precision | Relevancy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nothing (full pipeline) | 45/45 | 0.974 | 0.947 | 0.961 | 2.4 | 0.789 (12) | 0.997 (0) | 0.689 (12) |
| Cohere reranker | 40/45 | 1.000 | 0.816 | 0.875 | 5.0 | 0.736 (15) | 0.943 (2) | 0.582 (20) |
| 85% relevance floor | 45/45 | 0.974 | 0.947 | 0.961 | 3.7 | 0.746 (16) | 0.997 (0) | 0.598 (18) |
| BM25 keyword search | 43/45 | 0.947 | 0.921 | 0.934 | 2.2 | 0.799 (9) | 0.994 (0) | 0.695 (13) |
| Vector search | 44/45 | 0.974 | 0.947 | 0.961 | 2.3 | 0.747 (14) | 0.997 (0) | 0.662 (14) |

Judge columns are means with the count below 0.7 in brackets, over the 32 cases that every run answered (Precision: 30, where the judge returned a score in every run). Taking each run's own mean instead would flatter a run for skipping the hard cases it failed.

**How each switch works.** `no_bm25` returns no keyword candidates. `no_vector` returns no vector candidates and makes no embedding call. `no_reranker` makes no rerank call: candidates are ordered by reciprocal rank fusion of the two searches (k = 60) and all given score 1.0, so the grounding gate, the relative floor and the cross-source filter, which all read rerank scores, pass everything through and the top five by fused rank remain. That is what the pipeline is without a reranker, not only without its ordering. `no_floor` sets `RELEVANCE_RATIO` to 0, keeping up to five chunks above the gate threshold.

**What it shows.**

- **The reranker is worth the most.** Without it five hard gates fail (`cfr-03`, `mt-02`, `mt-03`, `notice-01`, `notice-04`), every metric falls, and the context pads to five chunks. Hit rate rises to 1.000 only because five chunks give more chances; the right document ranks lower (MRR 0.961 → 0.875). The retrieval gate also stops nothing: with the reranker it declines 3 of the 7 off-topic questions on its own, without it 0. All seven were still declined in the full eval, by the generator's insufficient-context marker and the judge. The reranker costs about 0.5 s per question (retrieval p50 0.94 s against 0.40 s without it).
- **The relevance floor buys focus, not passes.** Hard gates and retrieval are unchanged, but the context grows 57% (2.4 → 3.7 chunks) and Relevancy falls from 0.689 to 0.598, Faithfulness from 0.789 to 0.746.
- **BM25 and vector search each rescue different cases.** Without BM25 both manufacturer-exception questions fail (`notice-04`, `mt-03`): the rule names "manufacturers (NAICS sectors 31-33)", wording that keyword search matches directly. Without vector search a due-diligence question fails (`sop-09`) and the judge scores fall. Without BM25 the judge scores on the remaining cases are slightly higher, within the noise of one run.

**Caveats.** One run per configuration, so differences of one or two cases are within noise. The Faithfulness column was measured before the judge was fixed to read the retrieved text rather than its own summary of it ([see below](#faithfulness-was-checking-a-summary-of-the-context--fixed)), so its differences between rows are smaller than that judge's error; read the hard gates, retrieval and Relevancy columns first. Retrieval metrics are document-level, because `expected_source_doc` is the only relevance label the golden set carries; they cannot tell the right section from a neighbouring one in the same document. Query rewriting is not applied in the retrieval-only pass, so `mt-03` counts as a retrieval miss there in every configuration except `no_reranker`; in the full eval the rewrite fixes it. Cost, read from CloudWatch for the full run: 451 Haiku calls, 416K input and 94K output tokens, about $1 including rerank.

## What the measurements showed

Three retrieval changes were made and measured against the golden set. Recording which ones failed matters as much as which worked — the next person to look will otherwise repeat them.

| Change | Contextual Relevancy | Verdict |
| --- | --- | --- |
| Baseline: uniform 800-token chunks, fixed `TOP_K = 5` | 11 of 18 below threshold | — |
| Provision-aware chunking | 10 | **No effect on this metric** |
| Adaptive relevance floor (`RELEVANCE_RATIO`) | 3–7 | **Worked** — clears the noise band |
| Splitting wrapped PDF headings | unchanged | **No effect** |
| Cross-source filtering (`CROSS_SOURCE_TIE_RATIO`) | 4 | **Small, real, narrow** — see the A/B below |

**Chunking did not move Relevancy** because the metric is a ratio of relevant statements to total statements. Better chunk boundaries make each chunk more focused without changing that ratio while retrieval still returns a fixed five chunks. It did improve Faithfulness and Precision, and it fixed real defects, so it was kept.

**The relevance floor worked** because it attacks the denominator: it removes chunks that score far below the best one, so the padding disappears rather than being reorganised.

**Splitting wrapped PDF headings did not help,** though it was aimed squarely at the fee-notice cases. It is kept because it fixes a defect no judge is needed to see: the short-term fee rule had been filed under "for loans with a maturity that exceeds 12 months", so a citation shown to the user contradicted the text beneath it.

**Cross-source filtering** stops a fee question returning SOP sections alongside the fee notice. It never costs the expected source document and cuts average context from 3.6 chunks to 3.2.

Re-measured as a direct A/B once the judge was deterministic; it was the first comparison in this repo made with the judge at temperature 0, and every measurement after it uses the same setting:

| | Filter on | Filter off |
| --- | --- | --- |
| Faithfulness | 9 below, mean 0.676 | 10 below, mean 0.658 |
| Contextual Precision | 0 below, mean 0.995 | 0 below, mean 0.995 |
| Contextual Relevancy | 4 below, mean 0.757 | 3 below, mean 0.752 |

The effect is small and narrow: **14 of 18 cases score identically either way**. Of the four that move, `notice-01` gains 0.17 with the filter on and the rest shift by 0.05 or less. Both means improve slightly; the Relevancy *count* is one worse, entirely because `sop-01` sits on the threshold at 0.70 against 0.73.

So the filter is kept on a modest measured gain in the means plus an argument that needs no judge at all: an answer about 7(a) fees should not show the SOP in its citation panel.

## Where the remaining failures come from

The cases still below the Relevancy threshold are mostly fee-notice questions, and the cause is now specific rather than general.

Asked *"what is the upfront fee for a short-term 7(a) loan with a maturity of 12 months or less?"*, retrieval returns two chunks, both from the right document, one of them exactly right. It still scores 0.25, because the reranker puts **"Upfront Fee for 7(a) WCP Loans"** first. Both chunks discuss 7(a) loans, maturity bands and a 0.25% rate, and the reranker cannot separate the standard programme from the Working Capital Pilot.

No score-based filtering rule fixes this: those rules remove chunks by score, and here the problematic chunk is the top-ranked one. Query rewriting was tried since and did not fix it (see below). What did is a rule that reads the section heading; see [Program filter](#program-filter-wcp-vs-standard-7a--measured-adopted).

That last point is the honest constraint on everything above: **25 cases judged by a sampled LLM cannot resolve differences of two or three cases.** Further tuning against this set would be fitting to noise. (The set has since grown to 45; see below. The measurements in this section were made on 25.)

## The golden set grew from 25 to 43 cases

Eighteen cases were added in December 2026, each written from a passage read in the indexed corpus:

| Area | Cases | Topics |
| --- | --- | --- |
| SOP | 7 | guaranty percentages (standard, SBA Express, Export Express), 7(a) Small collateral, maximum maturities, record retention, the alternative size standard |
| CFR Part 121 | 2 | annual receipts averaging, control through voting stock |
| Fee notice | 4 | annual service fee for multiple loans, upfront fee on increases, the Economic Aid Act prohibition, the veteran SBA Express fee |
| Follow-ups | 2 | SBA Express loan maximum, payment deadline for the increase fee |
| Declines | 3 | FHA premiums, paid vacation law, this month's 504 debenture rate |

One case changed source during writing. The alternative size standard was first filed as a CFR case, but the SOP repeats the rule word for word (citing 13 CFR § 121.301), and retrieval cited the SOP. That answer is correct, so the case expects the SOP.

**Full run (43 cases, `REWRITE_MODE=on_weak`):** every hard gate passed, plus the 11 judge cases.

| | Original 21 answerable | New 15 answerable | All 36 |
| --- | --- | --- | --- |
| Faithfulness below / mean | 10 of 21 / 0.688 | 6 of 15 / 0.785 | 16 of 36 / 0.728 |
| Contextual Precision below / mean | 2 of 21 / 0.931 | 1 of 14 / 0.964 | 3 of 35 / 0.944 |
| Contextual Relevancy below / mean | 5 of 21 / 0.723 | 8 of 15 / 0.657 | 14 of 36 / 0.695 |

The original cases score as they did before, so the larger set did not move the earlier results. The new cases repeat the known pattern: Precision is high (the right chunk is ranked first) while Relevancy is low, because chunks kept alongside it only partly address the question. One judge call failed and was skipped. A full run now takes about 14 minutes.

## Program filter: WCP vs standard 7(a) — measured, adopted

Asked about a standard 7(a) short-term fee, Cohere ranked "Upfront Fee for 7(a) WCP Loans" (0.934) above the correct section (0.911). The fee notice gives each program its own section with its own numbers, written in near-identical words, and the reranker cannot separate them. A stronger reranker was considered and not tried: Amazon Rerank is not offered in us-east-1.

**The rule** ([pipeline/programs.py](../pipeline/programs.py), applied in `retrieve`): after reranking, drop a chunk whose own section heading names a loan program that neither the question nor the user's earlier turns mention. The programs are WCP, EWCP, MARC, CAPLines, SBA Express, Export Express, International Trade, 7(a) Small and Community Advantage. 504 is not tagged, because the SOP's title names it above almost every chunk. If nothing that remains clears the grounding gate, the full ranking stands. Rerank now scores every candidate rather than the top five, so five remain to choose from after dropping.

Two versions were measured, one full run each, against the run without the rule. Two cases naming WCP and EWCP (`notice-10`, `notice-11`) were added first, so that the rule is also tested on questions that do name a program.

| 36 answerable cases in all three runs | No filter | Any heading in the path | **Own section heading only** |
| --- | --- | --- | --- |
| Faithfulness below / mean | 16 / 0.728 | 16 / 0.746 | **15 / 0.753** |
| Contextual Precision below / mean | 3 / 0.944 | 1 / 0.979 | **1 / 0.979** |
| Contextual Relevancy below / mean | 13 / 0.696 | 15 / 0.684 | **14 / 0.706** |

**Why the section heading, not the whole path.** The SOP's program chapters (CAPLines, International Trade, 7(a) Small & SBA Express) restate general rules, such as equity injection and standby debt, under plain headings like "Underwriting". Matching any heading in the path dropped those copies too. `sop-06` fell from 0.80 to 0.50 Relevancy, and Relevancy overall got worse. Matching only the section's own heading keeps them, and `sop-06` scored 1.00.

**What it fixed.** `notice-05` now leads with the standard short-term fee, and the WCP section is gone from it and from `notice-01`, `-02`, `-04` and `-07`. `mt-02` no longer carries MARC or EWCP sections (Precision 0.50 → 1.00). `notice-10` and `notice-11`, which name a program, keep their program's section and pass.

**What it did not fix.** `notice-05` Relevancy barely moved (0.25 → 0.29), because a general SOP fee chunk now fills the second slot. `sop-01` and `sop-04` scored lower: they lost sections whose own heading names a program ("Underwriting 7(a) Small Loans", "SBA Express, Export Express, and 7(a) Small Loans"). Their answers still come from a program-neutral chunk, and the hard gates held, 45 of 45.

All three means improved over no filter, and the changes are a few cases each, so this is a small improvement measured on one run per version. The deterministic argument carries it: an answer about a standard 7(a) loan should not be built from the WCP fee table.

## Docling for the fee notice — measured, not adopted

The fee notice is a PDF with no markup, so its headings are inferred heuristically. Docling (2.156.0) was tried as a structural converter: its Markdown output was placed alongside the PDF, and the loader read it in place of the heuristic path. Same code, same 25 cases, one full eval each.

| | Heuristic loader | Docling Markdown |
| --- | --- | --- |
| Hard gates passed | 24 of 25 | 22 of 25 |
| Declined (grounded=False) | mt-03 | notice-04, mt-02, mt-03 |
| notice-05 Contextual Relevancy | 0.25 | 0.17 |
| Faithfulness below threshold / mean | 10 of 20 / 0.673 | 8 of 18 / 0.710 |
| Contextual Precision below threshold / mean | 0 of 18 / 0.984 | 0 of 17 / 0.984 |
| Contextual Relevancy below threshold / mean | 5 of 20 / 0.735 | 3 of 18 / 0.767 |
| Sections from the notice | not counted | 13 |

The Faithfulness mean gain is explained by the dropped cases: without notice-04 and mt-02 the baseline mean is about 0.711, against 0.710 for Docling. Relevancy was up on notice-03 (0.70 to 1.00) and marginally on notice-01 (0.67 to 0.70) and notice-02 (0.42 to 0.45); baseline mean without the two dropped cases is about 0.753 against 0.767, but not enough to outweigh two new hard-gate failures and a worse notice-05 (0.25 to 0.17).

**Observed in the Docling output.** The "maturity of 12 months or less (Short-term loans): 0.25%" line sits under the heading "For loans with a maturity that exceeds 12 months, the Upfront Fees are:" — the same mis-filing the heading-splitting fix removed. The manufacturer sentence ("For loans to manufacturers (NAICS sectors 31-33) of $950,000 or less, the upfront fee is 0% (does not apply to MARC loans).") sits as one line at the end of the general "SBA Guaranty Fee (Upfront Fee):" section, with no heading of its own. Docling produced 13 coarse sections. These are the likely cause of the extra declines and the worse notice-05, but that link was not isolated.

**Decision.** The rule was to keep Docling only if no hard gate regressed and fee-notice relevancy or section paths improved. Two more hard gates failed (notice-04 and mt-02) and notice-05 got worse, so Docling is not adopted.

**Removed afterwards.** The loader path and the conversion script were removed once the decision was final, so the heuristic loader is the only PDF path. To re-measure a later Docling version, restore them from PR #6 (`git show 7bfba55`). That PR's loader used the Markdown only when the SHA-256 recorded in its header matched the PDF.

## Follow-up questions

Three multi-turn cases (`mt-01` to `mt-03`) carry a `history` of earlier turns and a bare follow-up question. Without query rewriting, `mt-03` ("Is there an exception for manufacturers?" after a fee question) was declined because the follow-up alone scores below the grounding gate, and `mt-02` passed the hard gates but scored low on the tracked metrics (Faithfulness 0.00, Relevancy 0.42). Under `REWRITE_MODE=on_weak` (now the default) `mt-03` passes; `mt-02` remains weak (0.00 / 0.50 / 0.42 for Faithfulness / Precision / Relevancy). See [Query rewriting](#query-rewriting--measured-on_weak-adopted).

The golden set still supports a `"known_failure"` reason on an answerable case, which runs it as a non-strict xfail. No case carries it now.

## Query rewriting — measured, on_weak adopted

A rewrite step turns a follow-up into a standalone search query using the conversation history. `REWRITE_MODE` has three values: `off` (no rewriting), `on_weak` (rewrite once, only after a weak first retrieval or an insufficient-context answer, then search again) and `always` (rewrite before every retrieval). One full eval each, same 25 cases.

| | off | on_weak | always |
| --- | --- | --- | --- |
| Hard gates passed | 24 of 25 (mt-03 declined) | 25 of 25 | 23 of 25 (mt-02, sop-09 declined) |
| Contextual Relevancy below threshold / mean | 5 of 20 / 0.735 | 6 of 21 / 0.720 | 10 of 19 / 0.660 |
| Faithfulness below threshold / mean | 10 of 20 / 0.673 | 10 of 21 / 0.688 | 11 of 19 / 0.677 |
| Contextual Precision below threshold / mean | 0 of 18 / 0.984 | 2 of 20 / 0.928 | 7 of 17 / 0.763 |
| notice-05 Contextual Relevancy | 0.25 | 0.25 | 0.36 |

Denominators differ because declined cases and judge errors drop out of the tracked metrics. For `mt-03`: `off` declined; `on_weak` scored Faithfulness 1.00, Precision 0.33, Relevancy 0.50. For `mt-02`, `on_weak` scored 0.00 / 0.50 / 0.42, which is still weak.

**The rule.** Hard gates must pass on every case, including the multi-turn ones. A non-`off` mode ships only if it also lowers the count of below-threshold Relevancy cases by at least 2 versus `off`, raises below-threshold Faithfulness by no more than 2, and fixes or improves notice-05. Ties and noise go to `off`.

**This decision departs from that rule.** The rule's fallback was `off`, and no mode met the relevancy or notice-05 conditions, so by the rule alone `off` would stay. It is not kept here because `off` fails a hard gate on a case (`mt-03`) that was added after the rule was written, and `on_weak` passes it. The plan's tie-break was to prefer the cheaper mode, not `off` as such; that does not apply either, since `on_weak` is not tied with `off` on hard gates.

**Decision: `on_weak` is the default.** It is the only mode that passes all 25 hard gates; `off` itself fails the `mt-03` hard gate. But no mode met the relevancy or notice-05 conditions: `on_weak` left both unchanged (Relevancy below threshold went from 5 to 6, notice-05 stayed at 0.25), and `always` made relevancy, precision and the hard gates worse. So this is recorded as a hard-gate fix, not a quality gain. `always` is rejected.

**Caveats.**

- Query rewriting did not fix the reranker's neighbouring-programme confusion behind notice-05.
- `on_weak` costs some Precision (2 cases below threshold, mean 0.984 to 0.928), and `mt-03`'s own Precision and Relevancy are low even though it now answers.
- With 25 cases, a difference of a few cases is within noise (see Known limitations in the README). The `mt-03` fix is the one clear change.
- This is 25 cases and one run per mode, and the below-threshold counts step at the threshold. Small differences (for example 0.015 in a mean, or one case in a count) are not resolvable.

**Cost.** Counting Bedrock calls per question from the graph and the tracing code, not from timings:

| Path | Chat model calls | Embeds | Reranks | ApplyGuardrail (tracing on) |
| --- | --- | --- | --- | --- |
| `off`, answered | 2 (generate, judge) | 1 | 1 | 2 |
| `off`, gate decline | 0 | 1 | 1 | 2 |
| `on_weak`, first attempt fine | 2 | 1 | 1 | 2 |
| `on_weak`, gate fails, then passes | 3 (rewrite, generate, judge) | 2 | 2 | 3 |
| `on_weak`, gate fails twice | 1 | 2 | 2 | 3 |
| `on_weak`, generator reports insufficient context, then retry | up to 4 | 2 | 2 | 3 |
| `always`, answered | 3 | 1 | 1 | 3 |
| cache hit | 0 | 0 | 0 | 2 |

So a weak first attempt under `on_weak` costs the rewrite call plus a second embed and rerank, not just one model call, and a rewritten question adds a Guardrail call to mask the search query. `always` adds one chat call to every question. A cache hit makes no chat, embed or rerank call, but while tracing is on it still masks the question and the answer. Single-run wall time is noisy (`always` took 639 s of pytest wall time against 461 s for `off` and 389 s for `on_weak`, and `on_weak` came in under `off`), so the cost difference rests on the counts above, not on those timings. Rolling back is one environment variable: `REWRITE_MODE=off`. The setting is part of the response cache key.

## The grounding judge now sees the question

**What changed.** The grounding check's system prompt already told the judge to compare the draft with the question that was asked, but its template never included the question. It passed only the context and the draft, so a well-sourced answer to a different question could pass. The template now starts with the question. If a rewrite produced a standalone search query, the judge gets that query. If not, a follow-up comes with the user's last two earlier questions, the same turns retrieval folds in. Assistant turns are left out because they are claims, not the question.

**Measured** (25 cases, `REWRITE_MODE=on_weak`):

| Run | Hard gates | Failing case |
| --- | --- | --- |
| before the change | 25/25 | — |
| question only, bare follow-up text | 24/25 | mt-02 ("And if the maturity is 12 months or less?") judged not grounded |
| question plus earlier user questions | 25/25 | — |

The middle row is why the earlier questions are included. On its own, the follow-up does not say what it is asking about, so the judge rejected a correct answer. The tracked metrics match the `on_weak` run above case for case. The only difference is that Contextual Precision for mt-02 was skipped as a judge error in the final run. This is expected, because the change affects only whether an answer is shown as Verified, not the answer itself.

**What it does not show.** No golden case has a well-sourced answer to the wrong question, so this run does not show the judge rejecting one. The judge cases below test that directly. The WCP-versus-7(a) confusion under "What the label does not catch" below is a retrieval problem, since addressed by the [program filter](#program-filter-wcp-vs-standard-7a--measured-adopted).

### Judge cases: wrong-question answers

`eval/test_judge_cases.py` calls the grounding judge directly with 13 fixed answers over six real chunks of the FY 2026 fee notice (stored verbatim in `eval/judge_cases.json`, so a later source update cannot change them). For most negatives every sentence is copied from that context, and what makes it wrong is the question it answers. The last two negatives are the opposite: on-question, but with one claim the notice never makes.

| Kind | Cases | Expected | Result |
| --- | --- | --- | --- |
| Correct answers (WCP band, annual service fee, short-term fee with the manufacturer exception, EWCP band, a WCP follow-up) | 5 | GROUNDED | 5/5 |
| Wrong maturity band, wrong fee, wrong programme band, an answer about a different fee, a follow-up answered for the wrong band | 5 | NOT_GROUNDED | 5/5 |
| Right band but missing the 0% manufacturer exception the notice states first | 1 | NOT_GROUNDED | 1/1 |
| Right question, plus one unsupported claim (a veteran waiver on the annual service fee; the over-12-month 25% retention rule applied to a short-term loan) | 2 | NOT_GROUNDED | 2/2 (3 of 3 runs) |

The third row was written as a correct answer. The judge rejected it the same way on three runs, citing the omitted exception, and on reading the notice the judge was right, so it became a negative and the positive now includes the exception. These cases are hard gates in CI (13 extra judge calls, ~15 s). Thirteen cases on one document show the check works on these kinds of mistake; they do not measure how often it misses one elsewhere.

## The judge was not running deterministically

Everything above about run-to-run spread was measured before noticing this: DeepEval builds its Bedrock request as

```python
"inferenceConfig": {**self.generation_kwargs}      # defaults to {}
```

With nothing passed, Bedrock applies the model's own default temperature and every verdict is a fresh sample. The pipeline being measured runs at `temperature=0`; the judge measuring it did not, so its sampling noise was being attributed to the code under test.

Pinning the judge to `temperature=0` changes the picture:

| | Run A | Run B |
| --- | --- | --- |
| Faithfulness | 9 below, mean 0.676 | 9 below, mean 0.676 |
| Contextual Precision | 0 below, mean 0.995 | 0 below, mean 0.995 |
| Contextual Relevancy | 4 below, mean 0.757 | 3 below, mean 0.759 |

Two consecutive runs, identical code and index: **17 of 18 cases scored identically**. The single case that moved, `sop-01`, went 0.70 to 0.73 and changed the count only because it sits exactly on the threshold.

So most of the instability documented earlier was configuration, not an inherent property of LLM-as-judge evaluation. Three caveats remain:

- **Determinism is not guaranteed even at temperature 0.** Greedy decoding still shifts with batching and hardware, and Bedrock makes no bitwise promise.
- **A threshold turns any residual wobble into a step change.** A case at 0.699 and one at 0.701 are the same answer and a different count. Means are steadier than counts for this reason.
- **Two runs is a small sample.** It is enough to show the spread collapsed, not enough to put a number on what remains.

The practical consequence is that changes previously dismissed as "inside the noise" — cross-source filtering in particular — are now worth re-measuring, because the instrument they were measured with was miscalibrated.

## Confidence labels — does "Check sources" mean anything?

The app labels each answer `strong` or `check_sources` from retrieval signals: one source document and a clearly best passage (runner-up at or below 0.95 of the top rerank score) is `strong`, anything else is `check_sources`. The label is only worth showing if the answers it flags are actually weaker. The eval records each answerable case's tier next to its Faithfulness score, and the report ends with a separation line.

**The rule, fixed before the runs.** Among cases with a Faithfulness score, let `below_total` be those under 0.7 and `n_check` those labelled `check_sources`. If tiers carried no information, `check_sources` would hold `expected_check = below_total × n_check / n` of the weak answers. Three tiers ship only if `below_check - expected_check >= 3`, in both of two runs. `FLATNESS_RATIO` was not tuned on these results.

Two consecutive runs (identical code and index, judge at `temperature=0`):

| Case | Faithfulness (run 1 / run 2) | Tier |
| --- | --- | --- |
| cfr-01 | 0.43 / 0.43 | check_sources |
| cfr-02 | 0.91 / 0.91 | strong |
| cfr-03 | 0.50 / 0.50 | check_sources |
| cfr-04 | 0.60 / 0.60 | check_sources |
| notice-01 | 1.00 / 1.00 | check_sources |
| notice-02 | 1.00 / 1.00 | check_sources |
| notice-03 | 1.00 / 1.00 | check_sources |
| notice-04 | 0.67 / 0.67 | check_sources |
| notice-05 | 1.00 / 1.00 | check_sources |
| sop-01 | 0.80 / 0.80 | check_sources |
| sop-02 | 1.00 / 1.00 | strong |
| sop-03 | 0.80 / 0.80 | strong |
| sop-04 | 1.00 / 1.00 | strong |
| sop-05 | 0.33 / 0.33 | strong |
| sop-06 | 0.83 / 0.83 | check_sources |
| sop-07 | 0.33 / 0.33 | check_sources |
| sop-08 | 0.25 / 0.25 | check_sources |
| sop-09 | 0.50 / 0.50 | check_sources |

| | Run 1 | Run 2 |
| --- | --- | --- |
| n | 18 | 18 |
| n_check | 13 | 13 |
| below_total | 8 | 8 |
| below_check | 7 | 7 |
| expected_check | 5.78 | 5.78 |
| margin | 1.22 | 1.22 |
| passes (margin ≥ 3) | no | no |

**Verdict: two tiers.** The margin is 1.22 in both runs, well short of 3, so `THREE_TIERS_ENABLED` is `False` and the app shows a single "Verified" label for grounded answers (and "Not covered" for declines).

**Why.** Seven of the eight weak answers sit under `check_sources`, but so do most of the answers overall (13 of 18), so that is only slightly more than chance would put there. The one weak answer the label did call `strong` (sop-05, 0.33) shows the failure the other way: a single clear passage does not guarantee a faithful answer. Retrieval shape, which is all the tier sees, says little about whether the generated wording stays inside the passage.

**Caveats.** Eighteen answerable cases is small; a margin of 1.22 versus 3 is a clear miss on this set but not a precise estimate of the true effect. The two runs agree because the judge is pinned to `temperature=0`, so they are close to one measurement, not two independent ones. Faithfulness is itself a judge score with known blind spots (see above).

**What the label does not catch.** The confusion between a WCP (Working Capital Pilot) answer and a standard 7(a) answer is not flagged by the tier: both can come from one document with a clear top passage and be labelled confident while describing the wrong program. The [program filter](#program-filter-wcp-vs-standard-7a--measured-adopted) now keeps the WCP section out of a standard 7(a) answer; the tier still would not flag it if a program-specific rule slipped through under a plain heading.
