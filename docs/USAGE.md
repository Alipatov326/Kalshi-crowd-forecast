# Running Crowd Forecast

[Project overview](../README.md) · [Research report](../reports/RESEARCH_REPORT.md)

## Quick start on Windows 64-bit

1. Install **Python 3.12 64-bit** from https://www.python.org/downloads/windows/ (3.11 also supported). During installation select the Python launcher. Use a 64-bit interpreter.
2. Clone the repository and open PowerShell in its root directory.
3. Run the following. Activation is optional; using the full interpreter path avoids execution-policy problems.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py demo
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Open the local URL Streamlit prints. Select **synthetic** and `data/demo.sqlite`. Stop the dashboard with Ctrl+C. To verify the interpreter:

```powershell
.\.venv\Scripts\python.exe -c "import sys,struct; print(sys.version); print(struct.calcsize('P')*8)"
```

The last line should be `64`. If `py -3.12` is unavailable, use the full path to the newly installed Python 3.12 interpreter.

On macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py demo
python -m streamlit run dashboard.py
```

All remaining examples use `python` to mean that virtual environment's interpreter. Keep your terminal in the project root. The demo writes only `data/demo.sqlite`, the explicitly synthetic CSV, and `reports/demo`. It does not use a token, call an LLM, access markets, or submit anything. Re-running it is idempotent for the same seed and generator version.

## Commands

Global options such as `--db` and `--mode` go **before** the subcommand.

```bash
python main.py init
python main.py demo
python -m unittest discover -s tests -v
python main.py --db data/demo.sqlite --mode synthetic backtest --out reports/demo
python main.py --db data/demo.sqlite --mode synthetic scores
python main.py --db data/demo.sqlite --mode synthetic weights
python main.py --db data/human.sqlite --mode human import-data --file data/authorized_human_forecasts.csv
python main.py --db data/human.sqlite --mode human export-data --file data/export.json
python main.py --db data/human.sqlite --mode human backtest
python main.py --db data/demo.sqlite --mode synthetic optimize --validation-start 2025-03-01T00:00:00Z --validation-end 2025-06-01T00:00:00Z
python main.py discover
python main.py tournament --name testing --dry-run --limit 3
python main.py tournament --name minibench --dry-run --limit 3
python main.py tournament --name futureeval --dry-run --limit 3
python main.py update-resolutions
python main.py tournament --name minibench --submit --limit 3
```

`weights` without a question prints a hypothetical panel of stored versions. For an actual event, supply `--question-id`; only the latest available version per identity is included. `scores`/`weights --as-of` supports historical UTC cutoffs.

Forecast a local open question with imported predictions:

```bash
python main.py --db data/human.sqlite --mode human forecast --question-id YOUR_LOCAL_ID --dry-run
```

For a Metaculus question, the API needs the **post ID as well as the question ID**. These IDs are different. Obtain both from `discover`; a page URL normally contains the post ID.

```bash
python main.py forecast --question-id QUESTION_ID --post-id POST_ID --dry-run
```

Use actual numeric IDs in place of the uppercase labels. Dry-run generates and saves forecasts but never posts predictions or comments. **An AI dry-run can still incur LLM charges.** Test on the bot testing area before competition use. Do not use open competition questions for an inspect-output, manually-adjust, rerun development loop; see the linked rules in the research report.

`discover` enumerates open binary posts for the configured official tournament slugs. An empty list is normal between question releases. It does not automatically choose a new seasonal tournament: update the `futureeval` slug in `config.yaml` from the official resources when seasons change. Current defaults were verified on 2026-12-25.

## Adaptive competition bot

### Offline JSON

Run `python -m src.competition < examples/competition.json` from Bash, or `Get-Content -Raw examples/competition.json | python -m src.competition` from PowerShell. In Python, call `src.competition.predict(request)`. Each request is self-contained and runs in memory.

- Supply a unique `id`, timezone-aware `as_of`, and `panel` of at least three probabilities keyed by `name@version`. A permitted market quote can be one input if the event definition matches. Keep the direction consistent with YES.
- Include earlier snapshots in `history` with the same fields plus `outcome` (0 or 1) and `known_at`. Each event must have one snapshot with forecasts available at that time. The bot ignores outcomes still unknown at the target time. The caller supplies the history on every request.
- Read `probability` from stdout. The `diagnostics` object explains the selection and whether coefficients act on probabilities or log odds. The example returns about 0.32679. Change version IDs whenever the source changes.
- The adapter accepts forecasts supplied by a competition runner. Use the Metaculus path below to generate AI predictions. No account writes or trading occur in offline mode.

### Metaculus

Configure the account and budget below, then use the testing area. AI generation can incur provider charges even during a dry run.

```bash
python main.py update-resolutions
python main.py tournament --name testing --model F --limit 1 --dry-run
```

Use `--model F` to override one tournament run or set `metaculus.submission_model` to `F` in `config.yaml` for the scheduled runner. Dry runs include the proposed explanation. Live submission requires `--submit` and AI mode. The `futureeval` alias points to `spring-futureeval-2027`. Verify the current [resources](https://www.metaculus.com/notebooks/38928/bot-tournament-resources-page/) and [rules](https://www.metaculus.com/notebooks/28751/futureeval-competition-rules/) before entering. Official scoring differs from the local metrics.

An agent can specify its own `model` in `config.yaml` to override `LLM_MODEL` with another provider model ID. This changes its version hash. All agents share the configured account and budget. The market agent abstains without verified evidence. The tournament runner does not fetch a community forecast or automatically add the price used in the historical study.

F starts with C. The defaults require at least 80 earlier matched events for fitting and 40 later ones for validation. Delayed outcomes, missing forecasts and version changes can increase the required history. Keep the SQLite database between runs. The `signed` section sets minimum counts, ridge penalty and validation margin. Weight caps and time decay apply to the arithmetic baselines. The logistic fits use unweighted complete events from the eligible history. See the [selection rule and results](../reports/CONTRARIAN.md).

## Bot account and keys

Use the official [participation page](https://www.metaculus.com/futureeval/participate/) and [resources](https://www.metaculus.com/notebooks/38928/bot-tournament-resources-page/). Create your human account, create a bot under **Settings → My Forecasting Bots**, and copy that bot's token. Complete the participation form and tournament registration specified there. The six internal agents are components of this one bot, not six entries.

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally:

```dotenv
METACULUS_TOKEN=your-bot-token
OPENROUTER_API_KEY=your-key
LLM_MODEL=an-exact-model-id-available-to-your-account
```

Select a model from your provider's current catalog. No model is selected automatically. ChatGPT subscriptions do not supply this project with API credits. `config.yaml` defaults to OpenRouter's chat-completions interface, which can route to different model providers through one API. Another compatible provider can be used by changing `base_url`, `key_env`, and `model`; provider-specific options may differ. Direct non-compatible Anthropic/Gemini APIs are not implemented.

Configure a small spending cap at the provider. The local defaults reserve $0.50 per call against $5/day in UTC. Change the reservation to a conservative upper bound for your chosen model, token cap, and any search/tool fees. Successful calls use reported `usage.cost` when present. Otherwise the reservation remains the accounted cost, including failed calls with uncertain billing. **This client-side ledger is not a guarantee of the provider's invoice**, particularly with unreported search costs, pricing changes, or deletion of the database. The provider-side cap is the hard spending control.

The optional `llm.web_search: true` uses OpenRouter's native web plugin and requires a compatible model. It is off by default. Without it, agents have question text and model knowledge, not an independent live news feed. Source URLs from the model are labeled unverified; provider citation annotations are recorded separately. Changing a material agent configuration produces a new hashed version automatically. Use pinned model versions where possible; upstream changes behind an alias cannot be detected automatically.

## The models

| Model | Definition | Cold start |
|---|---|---|
| A | Arithmetic mean of eligible forecasts | Equal weights |
| B | Weights proportional to `(BS + epsilon)^(-alpha)` | Prior Brier until `min_history` observations |
| C | Same transformation using shrinkage-adjusted Brier | Prior at zero history, gradual shrinkage thereafter |
| D | Individual forecasters and historically selected best agent | Best-agent benchmark abstains until an agent reaches `min_history` |

Defaults: epsilon .02, alpha 1, prior .25, prior strength 20, minimum history 20, minimum available identities 3. Lower Brier is better. Model C remains the default for live submission. Missing or failed forecasts are excluded and weights renormalized. No forecasts are fabricated. The minimum counts distinct identities; it does not certify independence.

Advanced switches in `weighting` support weight caps, exponential transformations, rolling windows, decay, category/horizon subsets and histories matched across eligible forecasters. They are off by default. A weight cap must be feasible for the available panel, otherwise aggregation fails instead of quietly changing it. `evaluation.cluster_bootstrap: true` enables cluster resampling; `bootstrap_block_size` greater than 1 enables circular time-block resampling when clustering is off.

Dashboard sliders are research previews only. They cannot change live configuration or submit to Metaculus. To change a future live run, deliberately edit `config.yaml` outside the active-question development loop.

## Import schema and audit trail

`data/example_human_forecasts.csv` is a **fictional format example**, not acquired human data. Its mode is `synthetic` to prevent accidental use as real evidence. Save a separate copy as `data/authorized_human_forecasts.csv`, replace its rows with your authorized records and change `mode` to `human`; choose a separate database. The engine never derives Brier scores from a leaderboard.

| Field | Meaning |
|---|---|
| question_id | Stable event ID shared by all forecasts of the event |
| title, close_time, resolve_time | Text, scheduled forecast cutoff, scheduled event resolution; timezone required |
| category, source, cluster | Optional classification, provenance, dependence group |
| forecaster_id, version | Persistent identity and method version |
| timestamp, probability | Actual forecast timestamp and YES probability in [0,1] |
| mode | `human`, `ai`, or `synthetic` |
| reasoning, sources | Explanation and JSON-encoded source list |
| model, provider, cost_usd | Model provenance and actual/estimated API cost |
| outcome, known_at | Both empty if unresolved; otherwise 0/1 and time the outcome became available |
| config | JSON-encoded method configuration; immutable per identity/version |

Optional export columns include description, criteria and post_id. CSV uses UTC-offset ISO timestamps and standard CSV quoting. JSON is a list of equivalent row objects. Import is atomic: malformed records, conflicting duplicates, or forecasts after known outcomes reject the whole file. Identical duplicates are ignored. Export includes the latest resolution only; preserve the original SQLite database if you need all resolution revisions. Outcome revisions in SQLite are versioned by availability time.

Question cutoffs and criteria cannot silently change in an existing ID. If Metaculus revises them, processing fails visibly; investigate and version the question deliberately. This conservative choice protects the historical evaluation but can reduce automated coverage. Imported timestamps and provenance are trusted assertions, not cryptographic proof that a prediction existed historically.

## Backtesting and research

A single eligible prediction per identity/event is selected strictly before `scheduled_close_time - cutoff_lead_hours`. By default that is the scheduled close, with a seven-day maximum age. Updates never add independent historical observations. Live scores use only resolutions observed before the forecast time; retrospective inputs must supply true availability dates. HTTP resolution monitoring timestamps the first local observation conservatively, rather than backdating access.

Reports contain mean Brier, clipped log loss, fixed-.5-reference Brier skill, ten-bin calibration error/curves, threshold accuracy, coverage, category/horizon breakdowns, individual results, matched-question results, error correlations and overlap counts. A/B/C/F and the reversal of A are evaluated on the same events and available panels. Coverage excludes wholly unobserved events; it is not tournament-wide coverage. Best-agent comparisons use their common event subset and past-only selection. Forecast-error correlations are descriptive; shared outcome noise can create correlation even without copied reasoning.

`optimize` searches alpha, epsilon and prior strength on a declared chronological validation interval using only outcomes known by its end. It writes results but never changes config. Freeze the chosen settings before evaluating a later test interval. There is no random train/test split. Changing the cutoff, panel design, or candidate grid after seeing test results is still overfitting. The bundled demo is a functional demonstration, not an untouched empirical test set.

## Metaculus behavior and recovery

The adapter follows the official no-framework template's authentication, listing, prediction and private-comment wire formats. GETs have timeouts, pacing, and bounded retries for transient failures. Non-idempotent POSTs are never automatically retried. Null/redacted text and unsupported questions are skipped or rejected. API limits can differ by account; increase pacing on 429s.

Before sending, the bot refreshes the post, checks open status, question text and any existing account forecast, then commits a local journal entry. Forecast and comment are separate remote requests. A crash or timeout cannot be made fully atomic with SQLite, so uncertain states block further automatic sends:

| Journal state | Meaning and action |
|---|---|
| complete | Forecast and explanation acknowledged; no further send |
| forecast_pending / forecast_unknown | Inspect your bot account and provider response; do not clear blindly |
| comment_pending / comment_unknown | Forecast was acknowledged, comment may be missing; inspect private comments and add only the missing explanation through an authorized recovery process |

There is intentionally no bulk “retry all unknowns” command. The API does not provide an idempotency guarantee used by this implementation. Back up the journal, confirm the remote state, and repair only the specific record if needed. Do not remove state to force a second tournament forecast.

## Optional markets

Read-only connectors support explicit market IDs:

```bash
python main.py market --platform kalshi --market-id ACTUAL_TICKER --out data/kalshi_quote.json
python main.py market --platform polymarket --market-id ACTUAL_MARKET_ID --out data/polymarket_quote.json
```

They retain titles, settlement text, probabilities where interpretable, bids/asks, volume, source timestamps where available, retrieval timestamps and raw provenance. Kalshi uses a valid YES bid/ask midpoint; Polymarket uses the explicitly identified YES outcome price. These are indicative probabilities, not trading recommendations or guaranteed execution prices. No orders exist in this code.

`verify_match` compares complete structured event definitions, deadlines, thresholds, operators, units, settlement sources, timezones and void rules; it also requires high declared confidence, matching criteria hashes and a fresh source timestamp. This is a validation gate, **not an implemented semantic extraction/search model**. Automatic market discovery, reliable prose-to-spec matching and end-to-end integration into the scheduled panel remain unfinished. `run_panel(..., market_evidence=...)` is an extension point for a validated autonomous connector. By default the market agent abstains, and optional Model E is not evaluated. Never add ad-hoc human mappings for open competition questions in violation of the competition rules.

## Scheduling with persistent state

The simplest deployment is Windows Task Scheduler on your own computer. Set these environment variables for the task user:

```powershell
$env:BOT_STATE_DIR = 'C:\ForecastingBotState'
.\.venv\Scripts\python.exe scripts\scheduled_run.py --name minibench
# Only after testing and registration:
.\.venv\Scripts\python.exe scripts\scheduled_run.py --name minibench --submit
```

Use the virtual environment's full `python.exe` as the task's Program, `scripts\scheduled_run.py --name minibench --submit` as arguments, and the project directory as **Start in**. Repeat every 20 minutes, allow network access, and select “Do not start a new instance.” Schedule settings are under your control. Resolution monitoring runs before forecasts on each cycle. Store secrets in `.env` protected by your OS account; never put them in task arguments. Schedule an independent resolution-only run if you need a different cadence.

A supplied Actions workflow uses a **trusted self-hosted runner with durable disk**. It does not pretend GitHub-hosted local storage survives:

1. Use a private repository and a trusted runner labeled `forecasting`.
2. Set repository variables `BOT_STATE_DIR` (absolute persistent path outside the checkout), `LLM_MODEL`, `BOT_TOURNAMENT` and `ENABLE_FORECAST_SCHEDULE=true`.
3. Add repository secrets `METACULUS_TOKEN` and `OPENROUTER_API_KEY`.
4. Default runs are dry-run. Set `LIVE_SUBMIT=true` only for an entered bot you intend to submit.
5. Adjust the cron expression in `.github/workflows/forecast.yml` for your desired schedule.
6. The SQLite database remains in `BOT_STATE_DIR`; `backup.py` makes a consistent backup after each run, including WAL state. Add your normal off-machine backups. The workflow serializes runs and never runs untrusted PR code on this runner.

The hosted CI workflow is only for tests. It uses disposable synthetic state. Do not run live forecasting on a fresh hosted runner without implementing a durable transactional state backend. Credentials, runtime DBs and logs are excluded by `.gitignore`.

## Files

- `src/weighting.py`, `aggregation.py`, `scoring.py`: mathematical core.
- `src/database.py`, `io.py`, `models.py`: validated storage and data exchange.
- `src/evaluation/backtest.py`: chronological replay, metrics, intervals and tuning.
- `src/forecasters/panel.py`: isolated provider calls and versioned identities.
- `src/connectors/`: HTTP, Metaculus and optional read-only markets.
- `src/tournament/runner.py`: aggregation, explanation and submission journal.
- `dashboard.py`: read-only Streamlit research views.
- `tests/`: deterministic mathematical, storage and mocked integration tests.
- `data/synthetic_forecasts.csv`: generated by the demo.
- `reports/`: research, validation and demo results.

Dependencies have version constraints in `pyproject.toml`; `requirements-tested.txt` records the direct versions used for validation. The code targets Windows 64-bit with Python 3.11/3.12. This delivery was executed on Linux/Python 3.12; Windows CI is supplied but was not run here.
