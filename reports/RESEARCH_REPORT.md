# Brier-weighted crowds: methodology, access audit and limitations

Prepared 2026-11-24. Software version 0.1.0. Research hypothesis: past individual forecasting accuracy can improve an aggregate relative to equal weights. It is a hypothesis, not an established property of this implementation.

## 1. Data-access investigation before implementation

Official sources inspected:

1. [Metaculus API documentation](https://www.metaculus.com/api/)
2. [FutureEval participation](https://www.metaculus.com/futureeval/participate/)
3. [Official competition rules](https://www.metaculus.com/notebooks/28751/futureeval-competition-rules/)
4. [Official starter repository](https://github.com/Metaculus/metac-bot-template), including `main_with_no_framework.py`
5. [Official forecasting-tools framework](https://github.com/Metaculus/forecasting-tools)
6. [Bot tournament resources](https://www.metaculus.com/notebooks/38928/bot-tournament-resources-page/)
7. [Current FutureEval season](https://www.metaculus.com/tournament/fall-futureeval-2026/)
8. [MiniBench](https://www.metaculus.com/futureeval/minibench/)

### Access finding

Ordinary authenticated access is insufficient to acquire a general individual-level crowd dataset. The documented gateway can redact fields, and backend schemas do not imply permission.

| Needed input | Ordinary-account finding |
|---|---|
| Other people's individual forecasts and persistent IDs | No general authorized panel feed established |
| Own forecast history and timestamps | Available for the authenticated account |
| Resolved outcomes | Conditional on prior participation or project access |
| Current tournament questions | Metadata and eligible open question text available |
| Public performance records | A visible leaderboard is not individual forecast/Brier data; API access restricted |
| Other competing bots' predictions | No general retrievable individual-history feed established |
| Historical datasets | Project-scoped access/export requires an appropriate grant; unrestricted access is separate |

The documentation also requires prior written permission for using Metaculus data to develop/evaluate algorithms; commercial use needs a separate agreement. Confirm the research use covered by your participation/access grant or request permission before importing a Metaculus dataset. No human forecasts were downloaded, and no restricted endpoints were bypassed. Access can change; the audit is dated rather than treated as permanent.

Consequently, this release owns its internal AI-agent prediction records prospectively and offers imports for separately authorized data. It does not claim local ownership of forecasts removes restrictions attached to Metaculus question data or outcomes.

### Competition implications

One aggregate is submitted through one account. The rules require autonomous forecasts and explanatory comments, prohibit blind copying of community predictions, and prohibit human adjustment in response to outputs on open/upcoming competition questions. This release supplies no community forecast to its agents. Use testing questions for development.

The resources specify private comments and one forecast per question. They identify `minibench` and the verified seasonal slug `fall-futureeval-2026`. Official rankings use spot peer scoring, distinct from this project's local binary Brier scores. Local improvement does not necessarily improve official rank. Eligibility and registration remain the entrant's responsibility under the linked rules.

The implementation uses the official template's direct HTTP conventions, rather than depending on the larger forecasting-tools framework. That keeps the numerical engine and demo small and platform-independent. No authenticated API access or paid LLM call was performed during development.

## 2. Estimands and mathematical design

For a forecaster version i and eligible resolved events j,

`BS_i = mean((p_ij - y_j)^2)`.

An observation is an event at one predefined cutoff, not a forecast update. Every forecast is a YES probability; outcomes are binary. Brier is on the [0,1] scale, not the doubled binary multiclass convention. A .5 reference yields a Brier of .25 on every event.

A uses `sum(p_i)/n`. B uses normalized `(BS_i + epsilon)^(-alpha)` among available forecasters. Histories shorter than `min_history` use the common prior; this deliberate eligibility rule prevents a one-observation perfect score from dominating. Setting `min_history=0` enables the unthresholded formula, while new forecasters still receive the prior.

C uses `(N_i BS_i + lambda BS_prior)/(N_i + lambda)` before the same transformation. Unlike B, C gradually uses a short history; it does not additionally impose B's hard threshold. With no history all agents have prior score and equal weights. Epsilon prevents singularities at zero Brier. Weights are computed in log space for numerical stability.

Optional decay replaces N with the sum of age weights, measured from resolution availability, and BS with their weighted mean. This is an explicitly chosen information-mass convention, not a claim that the sum is a Kish effective sample size. Rolling windows operate on resolution availability. Cap projection preserves proportional weights among uncapped agents. Exponential transforms use `exp(-alpha * BS)`. All are off initially to keep the primary comparison interpretable.

Versions are distinct forecasting methods. Only the latest eligible version of each identity contributes to an event, while historical accuracy remains version-specific. A prompt/model configuration change hashes into the version; actual model aliases may change upstream without notice, so stable provider versions are preferred.

## 3. Temporal design and leakage controls

At decision time t, historical outcomes must have `known_at < t`; future resolutions, including the target event, never enter weights. Historical predictions must predate their chosen event cutoffs, the historical outcome availability, and t. The historical cutoff itself must have passed. A known outcome at the target cutoff excludes that evaluation case.

The default cutoff is the scheduled close, not the realized resolution time. Thus an early outcome cannot move the cutoff retrospectively. Forecasts older than seven days relative to the cutoff are excluded by default. A nonzero cutoff lead is configurable. Scheduled resolve time is used for horizon labels; it is not treated as proof of outcome availability. Revisions to outcomes are timestamped and selected as known at each decision time.

The live monitor records availability when it actually observes an outcome. This may delay learning, but it cannot claim to have known data before retrieval. Imports rely on honest historical availability timestamps. The fixed snapshot scheme is reproducible, but different question windows and update schedules can still leave residual horizon confounding. Optional horizon buckets are coarse, not a complete adjustment.

Retrospective calls to an LLM can contain knowledge of an already resolved outcome from pretraining, retrieval, or provider state. Changing a prompt's date does not remove that knowledge. Such calls must not be represented as genuine historical forecasts. This bot rejects locally recorded forecasts after known outcomes, but cannot verify a dishonest imported timestamp or remove latent model knowledge. The synthetic demo avoids making any claim about empirical LLM skill.

## 4. Evaluation and uncertainty

A/B/C use the same available panel on the same eligible events. Missing predictions reduce coverage, not the denominator of a different model's matched comparison. Individual-agent performance is reported both on each agent's coverage and on the full shared intersection. Historical matched-panel weighting is optionally available. Cross-agent raw Brier comparisons can still reflect question difficulty or selection; unmatched rankings are descriptive.

Metrics include Brier, clipped log loss, accuracy at .5, ten equal-width calibration bins, expected calibration error, and Brier skill against a common .5 reference. Category and forecast-horizon reports expose heterogeneity. Brier skill is diagnostic, not a replacement for the requested Brier-based weights. Error-correlation matrices include pairwise overlap counts because missing coverage can make correlations incomparable.

For each common event, the primary difference is weighted loss minus equal-weight loss. Negative favors weighting. The default percentile bootstrap resamples paired event differences, preserving paired comparisons. Cluster resampling uses event cluster IDs; circular block resampling retains local time ordering within sampled blocks. Choose meaningful clusters/blocks before inspecting results, and assess sensitivity. These intervals condition on the realized fitted forecast path; they do not fully include parameter-selection uncertainty or arbitrary long-range dependence.

The historical best-agent comparator uses only eligible past outcomes and has no prediction until some agent meets the sample threshold. Ties are deterministic. Its comparison with C uses their common subset, not C's entire dataset.

Chronological grid validation searches 27 alpha/epsilon/prior-strength combinations. Only events resolved by validation-end can score candidates. The optimizer does not run or tune on a final test set and does not modify live configuration. A credible study needs an untouched later period, preregistered analysis choices, enough resolved events, and prospective collection across multiple rounds.

Coverage in the local report means resolved observed events with a valid outcome-unknown cutoff. Entirely missing events are absent from that denominator. It must not be advertised as tournament-wide coverage. The software skips continuous, discrete, multiple-choice, grouped and conditional questions, so practical tournament coverage can be much lower.

## 5. Demonstration result

Seed 42 generates 240 synthetic events, six differently noisy forecasters, a shared error component, missing forecasts and delayed outcomes. It deliberately permits unequal skill but does not guarantee the weighting estimator can identify that skill reliably. Run `python main.py demo` to generate the dataset in `data/` and the full results in `reports/demo/`. The [reference metrics](reference/metrics.json) preserve the original run.

The observed values are summarized in `DEMO_RESULTS.md`. Both weighted aggregates have a very small average advantage in this seed, but both paired 95% intervals include zero. This is an **inconclusive synthetic demonstration**, not evidence of improved real-world or tournament forecasting. It is not a final test set because the simulator design and implementation were developed together.

## 6. Operational safeguards and unfinished extensions

SQLite records identity/configuration, question metadata, forecast timestamps/probabilities/reasoning/sources, horizon, provider, cost, versioned outcomes, live score snapshots, aggregate weights and configurations, submission states, backtest reports and API usage. Event status is obtained by joining to questions/resolutions. IDs, constraints and transactional imports prevent silent overwrites. A schema version rejects unknown future formats; upgrades beyond version 1 are not yet provided.

Agent calls receive no other panel output. This separation is operational isolation, not statistical independence. Five role calls to one base model may be strongly correlated; the sixth market role abstains by default. Current-news research requires explicitly enabled supported web search. Without it, this is a question-text/model-knowledge baseline with no claim of up-to-date external evidence. Model-reported citations are not automatically verified.

Submissions are explicit and journaled. Network success plus local commits cannot be atomic, so uncertainty blocks automatic retries. A human operator must resolve ambiguous delivery state before continuing; that is operational recovery, not an invitation to revise a forecast. Separate comments can fail after a forecast succeeds. Durable scheduling uses a self-hosted runner and a persistent database path with SQLite backups.

The optional Kalshi and Polymarket connectors include a structured equivalence check. Mock tests cover Polymarket outcome orientation and rejection of incomplete matches. Automatic discovery, semantic settlement parsing, and a full external-consensus benchmark are unfinished. The gate cannot establish semantics merely because a caller supplies matching descriptors. A reliable autonomous upstream verifier must check them. Missing or stale quotes are not converted to invented probabilities. No real-money execution exists.

Other limitations: no full tournament-format coverage; no special hierarchical correction for question difficulty beyond matched comparison; no causal proof that weighting helps; no live account certification; no exhaustive adversarial prompt-injection assurance; no provider invoice guarantee from estimated costs; and no automatic reconciliation of changed question definitions. These limits are explicit rather than hidden behind placeholder success states.

## 7. Additional primary API references

- [OpenRouter API reference](https://openrouter.ai/docs/api/reference/overview): compatible chat-completion request/response interface.
- [Kalshi market API](https://docs.kalshi.com/api-reference/market/get-market): explicit ticker market metadata and dollar-denominated quotes.
- [Polymarket market API](https://docs.polymarket.com/api-reference/markets/get-market-by-id): explicit market metadata, outcomes and prices.

These optional connectors were inspected against official documentation; authenticated live functionality and live quote accuracy remain unverified.
