# CFR Complaint Intelligence V2

Decision-driven redesign of CFR complaint triage.

Design material is kept alongside the checkout but outside version control
(see `.gitignore`): `hld/` (high-level design), `lld/` (low-level design,
decision records `LDR-NNNN`, roadmap) and `cfr-v1/` (V1 source, reference only).
Code comments cite those documents by path or LDR number.

Current milestone: **Phase 5 (roadmap Phase E) — C04 router**. Intake (C01), understanding (C02),
primary selection (C03) and routing (C04) run in the worker; planning (C05) is still a placeholder.

## Layout

```
src/cfr_v2/
  contracts/    P1  typed contracts + canonical hashing
  state/        P2  SQL migrations, psycopg/psycopg2 access layer, repository
  artifacts/    P3  content-addressed artifact store (S3 bytes, Postgres metadata)
  llm/          P5  model client: gateway (safechain), rate limits, retries, budgets, fake; DSPy engine
  telemetry/    P6  OpenTelemetry / ee-logging facade (from V1), attribute allowlist, dev OTLP export
  runtime/      P6  durable runner on a Postgres job queue: lanes, leases, submit
  redaction/    masking personal data, with offsets: for case transcripts, procedures and help-center articles
  results/      reading a run's stage results, INTERNAL only: for the console and the evaluation exports
  registry/     P4  release manifests: load, pin, resolve; evidence source taxonomy (YAML + workbook)
  intake/       C01 BigQuery case source, normalization, admission
  understanding/ C02 (DSPy): Pass 1 allegations, requests, agent statements; Pass 2 claims, accounts, evidence needs
  selection/    C03 (DSPy): the customer's main complaint (primary claim), bound to the claim-set hash
  stores/       the LightRAG stores in Postgres: engine, build, append, checks; procedures and CHC build on it
  procedures/   Operating procedure PDFs: inspect, extract, redact, snapshot; procedure.search over their store
  routing/      C04 (DSPy): one vertical per claim from LightRAG sections and the vertical definitions
  optimize/     prompt optimization with DSPy against gold sets (GEPA, MIPROv2, COPRO); patches to review
  console/      the CFR console: a localhost website that runs every command below as a job (LDR-0023)
registry/       release manifests (releases/<id>.yaml), evidence source taxonomy (evidence_sources/<version>.yaml)
config/         ee-config template (config_gpt.example.yml); your config_gpt.yml and config/verticals/ are gitignored
tests/
  unit/         offline, no network
  telemetry/    ported V1 telemetry suite
  db/           needs docker-compose Postgres (+ RustFS for db/spike)
  _stubs/       stand-ins for private ee-* packages
```

## Setup (WSL2 Ubuntu)

Requires Python 3.12, either [uv](https://docs.astral.sh/uv/) or conda, and Docker
Desktop with WSL integration enabled for this distro (Settings → Resources → WSL Integration).

**With uv:**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . --group dev
```

**With conda:**

```bash
conda create -n cfr-v2 python=3.12 -y
conda activate cfr-v2
python -m pip install -U "pip>=25.1"   # --group needs pip 25.1+
python -m pip install -e . --group dev
```

With conda, run the commands below with `python` / `pytest` in the activated
environment instead of `.venv/bin/python` / `.venv/bin/pytest`.

**Then, either way:**

```bash
cp .env.example .env
cp config/config_gpt.example.yml config/config_gpt.yml   # fill in <...>; enterprise only

docker compose up -d          # Postgres 16 (5432) + RustFS S3-compatible store (9000, console 9001) + dev buckets
```

Enterprise-only packages (`safechain`, `ee-*`) install with `-e '.[enterprise]'`
from the internal Artifactory; everything runs without them.

Behind the corporate TLS-inspecting proxy, export `CFR_TRUSTSTORE=1` so BigQuery,
S3 and the gateway verify against the OS trust store. Nothing loads `.env` by itself:
put it there and `set -a; source .env; set +a`, or prefix the command with it. Don't call
`truststore.inject_into_ssl()` in code: injected after boto3 is imported, it
makes boto's TLS setup recurse until it hits `RecursionError`.

`CONFIG_PATH` (default `config/config_gpt.yml`) names the ee-config file. The
code never passes this path itself: `ee_config.load_config()` reads the variable directly. The
`redaction:`, `idaas:`/`models:` and `elf:` sections are read by ee_utils
redaction, the safechain gateway and ee-logging. The file holds hosts and IDs
per environment, and only the *names* of secret env vars. A relative path
resolves against the working directory, so deployments should set an absolute one.
In dev the ee-* packages are absent and the file is not read.

## Database migrations

```bash
set -a; source .env; set +a
.venv/bin/python -m cfr_v2.state.migrate
```

Run this after every pull that adds a migration. Intake and workers check the schema
at startup and refuse to run with `pending migrations: ...` until it is current.

## The console

Everything below can also be done from a website on your machine: admit cases, start and stop
the worker, run the trials, snapshots and store builds, score, route, check the gateway,
migrate and run the tests, then read each job's live log and download its files. It also shows
the pipeline by stage, each case run with its timeline and stage results, and the releases.

```bash
.venv/bin/python -m pip install -e ".[console]" "opentelemetry-api==1.39.1" "opentelemetry-sdk==1.39.1"
.venv/bin/python -m cfr_v2.console          # http://127.0.0.1:8765  (--port to change it)
```

- **Localhost only.** It listens on 127.0.0.1, refuses other host names, and every action
  carries a token from the page, so another website can't start jobs.
- **Settings come from `.env`,** read once at start and passed to every job; restart the
  console after editing it. The System page lists them, secrets hidden. **Make current** on
  Releases is the one setting the console writes (`CFR_RELEASE_ID`); it applies at once.
- **Releases:** **New release** copies a release's file with a new snapshot or knowledge
  document (stage versions stay as they are) and writes it to `registry/releases/` for you to
  commit; Make current is offered once its snapshot's store is complete in Postgres.
- **Each action is the terminal command,** run as a job under `var/console/jobs/<id>/`: its
  `log.txt`, `inputs/` (uploads) and `outputs/` (files it wrote). The job page shows the exact
  command line. Jobs run in their own process session, so restarting the console doesn't stop
  a worker or a build; a restarted console picks them up again.
- **Stop** sends SIGTERM (a worker finishes the cases it holds); **Force stop** sends SIGKILL.
- **A failed job says why:** the error line from its log, what it usually means and what to do,
  and **Run again** reopens its form. A finished job links to its usual next step (a snapshot to
  its build, a build to a release, a trial to routing its claims), filled in.
- **Before a job starts,** each command shows what it does as tags (calls gpt-5, writes the
  database, keep output local …) and, where it can, how many model calls it will make. Long jobs
  show their progress (`n of N`, time left) and can send a browser notification when they end.
- **Optimize** (LDR-0027): choose a prompt, write its gold template, check the filled
  workbooks, score the baseline, optimize; each run's results show the baseline and the
  candidate on the test split, the instructions it changed, and the patch to review.
- **The Pipeline page opens with what needs attention** (failed jobs and runs, blocked
  releases, runs waiting with no worker), each with its action. **Help** has the recurring tasks
  step by step and the glossary.
- **The worker form needs a cap** on queued runs and shows the queue first, so a worker can't
  start over a backlog by accident.
- **Case pages show INTERNAL stage results only** (claims, the selection, routing decisions).
  RESTRICTED artifacts (transcripts, source records) are never read. Trace and log links open
  Grafana (`CFR_GRAFANA_URL`, default `http://localhost:3000`).
- **Trial review files hold case or procedure text.** They stay in the job's `outputs/`
  (gitignored `var/`); delete the job from its page once reviewed.

## Running intake

```bash
set -a; source .env; set +a
.venv/bin/python -m cfr_v2.intake --synthetic 20 --seed 1                 # offline, synthetic rows
.venv/bin/python -m cfr_v2.intake --start-date 2026-09-01 --end-date 2026-09-07   # BigQuery (enterprise extra)
.venv/bin/python -m cfr_v2.intake --case-nos-from cases.xlsx --missing-out missing.txt   # BigQuery, listed cases
.venv/bin/python -m cfr_v2.intake --print-sql > intake.sql                # the BigQuery job's SQL, e.g. to check its cost
```

- **One way of choosing cases per run:** a resolution-date window, a list of case numbers, or
  synthetic rows.
- **`--case-nos-from`** reads a `case_no` column (`--column` for another header, `--sheet` for
  another worksheet) from an `.xlsx` or `.csv`. It runs the same query as a date window, with the
  date condition replaced by the list (one `ARRAY<STRING>` parameter), so filters, transcript
  matching and the baseline are the same as in production. The summary adds `requested` and
  `not_returned`; the numbers not returned go only to `--missing-out`.
- **`--seed`** picks synthetic case numbers. A case already admitted comes back `DUPLICATE` and
  nothing new is queued, so a second synthetic batch needs a new seed.
- **Release check:** intake refuses (exit 2) a release whose stage versions differ from the
  code's, before it touches anything (LDR-0022). `--allow-incompatible` overrides it.

**The two queries aren't in this repository**, as it is public and they name internal tables. BigQuery
intake reads `current_cases.sql` and `lumi_baseline.sql` from `config/structured_data/intake/` (git-ignored), or
the folder `CFR_INTAKE_SQL_DIR` names. `SQL_SHA256` in `cfr_v2/intake/source.py` pins each one: intake refuses
(exit 2) a file that is missing or changed, and `--print-sql` marks it. Synthetic intake needs neither. To
change a query, edit the file and run `tests/unit/intake` on that machine: only the test of the pin should
fail. Then update its hash (and `BASELINE_QUERY_VERSION` for the baseline's).

One BigQuery job returns the cases and each customer's LUMI baseline (approved account facts). The baseline is stored per case: the model-visible profile as INTERNAL,
the account ref map (`rel_id`, `cm15`) as RESTRICTED. A case without a match is still admitted and
counted under `NO_BASELINE` in the summary. `CFR_INTAKE_BASELINE=0` fetches cases only.

Intake is submit-only: it admits and enqueues. Workflows run in worker processes:

```bash
.venv/bin/python -m cfr_v2.runtime --max-cases 10     # run at most 10 queued cases, then stop
.venv/bin/python -m cfr_v2.runtime --max-calls 500    # take no new case once 500 model calls are made
.venv/bin/python -m cfr_v2.runtime --no-limit         # run everything until SIGTERM / Ctrl+C
.venv/bin/python -m cfr_v2.runtime --max-cases 10 --max-queued 10   # and don't start if more than 10 wait
```

Run as many workers as needed; any worker picks up jobs whose previous worker died.

Workers run C02, C03 and C04 for real (Pass 1, Pass 2, primary selection, then routing: about two
gpt-5 calls per case for C02, one for C03 with two or more claims, and two per claim for C04) and a
placeholder for C05, so **starting a worker sends every queued case to the model.**

- **Before claiming anything, a worker logs the queued and running jobs by release** and refuses
  to start (exit 2) while any belong to a release whose stage versions differ from the code's, or
  that was never pinned, or when more than `--max-queued` are waiting (LDR-0022). Jobs are left
  untouched. `--allow-incompatible` overrides the release check.
- **A worker needs a limit:** `--max-cases`, `--max-calls`, or a deliberate `--no-limit`. At a limit it
  finishes the cases it has and stops; the rest stay queued. Running cases can take the calls past
  `--max-calls`. The limit is per worker, so two workers do twice as much.
- **Check the queue before starting a worker,** and use `--max-queued` when testing: queued runs
  from earlier batches run too.
- **A case is stopped at 100 model calls** (`CFR_CASE_MAX_MODEL_CALLS`), with a warning at 50
  (`CFR_CASE_WARN_MODEL_CALLS`); 0 turns either off. A real case makes about 6, plus 3 per claim.

Try the stages on a few cases first:

```bash
python -m cfr_v2.understanding --sample 5 --out c02_trial   # counts, latency, tokens, cost projection per step
```

Pass 2 tags each evidence need with a source type from `registry/evidence_sources/`, in the
version the run's release manifest names (`evidence_sources:`; `evidence-sources-1` if none). New
intake uses `cfr-v2-phase-e` (`CFR_RELEASE_ID`). The business team proposes
changes to the source types through a workbook: `python -m cfr_v2.registry.evidence_sources
export|import|check` ([guide](lld/guides/evidence-sources.md); `lld/` is local).

The trial writes nothing to the state database or the artifact store. The review files in `--out` hold
redacted transcript excerpts: keep them local and delete them after review.

To score Pass 1 against the business team's gold-set workbooks (recall, precision, agreement):

```bash
python -m cfr_v2.understanding.score template --cases-file cases.txt gold_template.xlsx   # blank workbook
python -m cfr_v2.understanding.score run gold_*.xlsx --out pass1_score.json               # needs RESTRICTED access
```

## Procedures and routing (C04)

Routing sends each claim to one vertical, or `UNMAPPED` / `NO_ELIGIBLE_VERTICAL`, from the claim,
sections of the business's operating procedures found with LightRAG (`mix` mode), and the vertical
definitions (LDR-0019, LDR-0020, LDR-0021). Prepare once per update, in this order:

```bash
python -m cfr_v2.procedures snapshot /path/to/pdfs                         # extract, redact, store; prints the snapshot ref
python -m cfr_v2.stores setup                                              # once: the stores database (Postgres, pgvector)
python -m cfr_v2.stores build sha256:<snapshot>                            # ~3 gpt-5 calls per section; resumable
python -m cfr_v2.routing publish-verticals config/verticals/knowledge_document.txt      # prints the document's ref
```

- **The release pins both inputs:** `routing_verticals` (the document's ref) and
  `procedure_snapshot` in `registry/releases/<release>.yaml`. A run is routed with what its release
  names, so updating either means a new release.
- **The knowledge document is internal:** keep it in `config/verticals/` (gitignored), never in git.
- **Each snapshot has its own store in Postgres, named after it:** `cfr_procedures_<first 12 of its
  hash>` in `CFR_STORES_DATABASE_URL` (LDR-0049), a document per procedure and a chunk per section.
  The worker finds it from the release's `procedure_snapshot` and refuses one that is unfinished or
  doesn't hold exactly that snapshot's procedures. A later snapshot's store comes from an earlier
  one's, changed by the difference only, and the earlier store stays as it is:
  `python -m cfr_v2.stores append sha256:<later> --from sha256:<earlier> [--plan]`.
  `python -m cfr_v2.stores list` shows the stores; `delete` removes one no release pins.
- **A claim set with no claims is routed without any of this.** Any failed claim fails the stage,
  and the worker retries it. A search the gateway blocks routes that claim without sections.

Outside the workflow:

```bash
python -m cfr_v2.procedures search sha256:<snapshot> "a query"                            # try searches
python -m cfr_v2.routing sha256:<snapshot> \
  --verticals config/verticals/knowledge_document.txt --claims-from c02_trial --out router_trial   # trial + routing.xlsx
python -m cfr_v2.routing backfill --from-release <old release> --count-only               # route stored claim sets of failed runs
```

Trial, review and backfill files can hold claim or procedure text: keep them local and delete them
after review.

**Changing a stage's version** (any `STAGES` entry): add a release pinning the new version and make
it the default (`IntakeSettings.release_id`, `.env.example`). A unit test fails until you do, and
workers refuse to start while runs of the old release are queued (LDR-0022).

## Finding systems we don't have (LDR-0061)

```bash
python -m cfr_v2.gaps systems    # reads the procedure and CHC snapshots the current release pins
```

It writes `var/gaps/systems.xlsx`: the names our own documents use as places to look ("log in to X", "the X system"), each
with where it was found, for a person to check. It uses no model and no customer data, and prints counts only. **The workbook
quotes internal documents and names internal systems: keep it local.** Systems already known go in
`config/structured_data/known-systems.csv` (columns `name`, `aliases` separated by `;`, `status`), and terms that are no
system in `not-systems.csv` beside it (`term`, `match`: `name` for the whole name or `word`, `why`). Git ignores both. Listed
terms are pruned after the search, to a sheet called "left out".

## Prompt optimization (LDR-0027)

Every model prompt is a DSPy program with one predictor whose instructions can be optimized
against a gold set: C02 Pass 1 and Pass 2, C03 and C04.

```bash
.venv/bin/python -m pip install -e ".[optimize]" "opentelemetry-api==1.39.1" "opentelemetry-sdk==1.39.1"
# or from the console's Optimize area; on the command line:
python -m cfr_v2.optimize prompts                                    # the prompts, versions, readiness
python -m cfr_v2.optimize template c03.primary_selection --cases-file cases.txt --out gold_c03.xlsx
python -m cfr_v2.optimize check c03.primary_selection gold_c03_*.xlsx    # examples, problems, the split
python -m cfr_v2.optimize run c03.primary_selection gold_c03_*.xlsx --method gepa --budget light --cap 500 --out run1
```

- **Instructions only.** GEPA, MIPROv2 without demos, or COPRO rewrite the instructions; no
  examples go into the prompt, so nothing from a case can reach the repository.
- **Honest comparison.** The gold set is split by case (train, validation, test; fixed seed);
  the baseline and the candidate are scored on the held-out test split, with the difference and
  a 95% interval. Fewer than 20 examples is refused; fewer than 50 is warned about.
- **Capped.** Every model call goes through the gateway client and counts against `--cap`;
  progress prints as `[n/N]`. DSPy's own logs are silenced during a run: they would print whole
  examples.
- **Shipping a better prompt** is a reviewed change: when the candidate is better on test, the
  run writes `patch.diff` (the new instructions and the bumped program version). Apply and commit
  it, then make a release that pins the new version.
- **Gold workbooks and run folders hold case text:** keep them local and delete them after review.
- **Templates freeze the prompt's inputs.** Pass 1's is the existing gold workbook. Pass 2's lists
  each case's committed Pass 1 items; C03's its committed claims; C04's each claim with the
  procedure sections the router was shown (rebuilt from the snapshot it searched). Those sheets
  are locked; the labeller fills the answer columns, with dropdowns from the current release's
  taxonomy and verticals. A workbook filled against an older result is refused on upload.
- **Metrics:** Pass 1, F1 by quote overlap (as `score run`); Pass 2, claims matched by the
  allegations they group, then their fields and evidence sources; C03, the main complaint (and
  AMBIGUOUS on unclear cases); C04, the vertical. Feedback for GEPA holds counts, types and ids,
  never gold text.

## Model gateway (P5)

Stages call models through `cfr_v2.llm.GatewayModelClient`, which uses V1's access path
(safechain's model for a key in the `models:` section of `CONFIG_PATH`). Each worker process
builds the model once (safechain refreshes its IDaaS token) and runs model calls on one shared
asyncio loop (`model_loop()`), so all cases in the process share one concurrency cap and one
rate-limit cooldown. The model's `redaction: mode:` must be `disabled`: transcripts are already
redacted at intake, and the client refuses a model that would mask them again.

| Failure | Handling |
|---|---|
| 429 | every call in the process pauses (at least the `Retry-After`); doesn't use up attempts |
| timeout, 5xx, 408/409, connection error | retried with jittered backoff |
| 401 | model rebuilt with a fresh token, then retried |
| 403 firewall, content filter (prompt or output), refusal | fails the case at once (`ModelBlockedError`) |
| other 4xx, client bug | fails the case at once |
| output not matching the schema | asked again, then fails the case |
| retries or deadline exhausted | the run is retried later by the worker, not failed |

Limits and timeouts are `CFR_LLM_*` variables; see `.env.example`.

DSPy programs (C02 onwards) reach the gateway through the same client: `cfr_v2.llm.dspy_lm`
plugs a dspy 3.4 custom engine into `dspy.LM`, with DSPy's own retries, cache and history off
(LDR-0015). Run programs with `run_program`, which carries the case identity to each call.

To check the gateway from an enterprise host (a few real calls, synthetic text only):

```bash
python -m cfr_v2.llm.smoke   # model build, plain text, json_schema output, strict schema, trace headers
```

## Telemetry (LDR-0012)

Each case run is one trace: it starts at admission, continues in whichever worker
runs it (including after a crash), and links back to its intake batch.
Enterprise hosts export through `ee-logging` (the `elf:` section of the file named
by `CONFIG_PATH`). In dev, start the local stack and point both processes at it:

```bash
docker compose --profile observability up -d   # Collector (4318), Tempo, Loki, Prometheus, Grafana (3000)
export CFR_OTLP_ENDPOINT=http://localhost:4318
```

Then open Grafana at http://localhost:3000. Two dashboards, linked to each other:

- **CFR pipeline**: case runs through the stages. Queue and progress, a rough time left, time per
  stage, model calls, latency and tokens per program (`cfr.llm.calls`, `cfr.llm.call.duration`,
  `cfr.llm.tokens`), gateway retries and blocks, claims by vertical, workers, and failed or slow
  runs and calls in Tempo.
- **CFR LightRAG build**: a store build's progress, time per stage, slow traces and logs.

Span attributes are allowlisted
(`src/cfr_v2/telemetry/attributes.py`) and never carry transcript or redaction-map content.

## Tests

```bash
.venv/bin/pytest                         # everything; db tests skip if Postgres/RustFS are down
.venv/bin/pytest tests/unit tests/telemetry   # offline only
.venv/bin/pytest tests/db -m "not slow"  # Postgres-backed, excluding crash/throughput spike
.venv/bin/pytest tests/db/spike -s       # runtime validation (LDR-0002 criteria), prints throughput
CFR_DB_DRIVER=psycopg2 .venv/bin/pytest tests/db   # same suite on psycopg2
```

```bash
.venv/bin/ruff check src tests           # lint: no errors are expected
.venv/bin/ruff format src tests          # layout: run it before committing
```

A function over the complexity limit fails the lint (`pyproject.toml`). Split it rather than adding a
`noqa: C901`; those in the code are from before the limit.

Every pull request runs the lint, the layout check, the offline tests and the database tests on GitHub
(`.github/workflows/checks.yml`), with the package versions locked in `requirements/ci.txt`. The throughput
tests (`tests/db/spike/test_throughput.py`) are not among them, as they measure the machine.

`CFR_TEST_NO_SKIPS=1` makes a database test that would skip fail instead, so a run without Postgres or
RustFS can't pass for a full one.

Unit tests block outbound network; `db` tests may reach `localhost` only;
`integration` tests are unrestricted and opt-in.
