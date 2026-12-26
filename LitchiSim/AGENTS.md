# LitchiSim contributor guide

## Execution artifacts and concurrent-agent handoff

Write task execution notes, progress, reports,
review records and temporary probes under the ignored
`LitchiHarness/output/<task>/<run>/` tree, including work on LitchiSim.
Set output paths explicitly. Do not append run history to tracked status or
component documents. Update tracked docs only for lasting code/feature fixes,
contracts or maintained usage changes. In an integrated workspace, see
`LitchiHarness/docs/ARTIFACT_POLICY.md` for run output conventions.
The root `tools/` and `tests/` directories in LitchiSim are local-only.
Keep both directories fully ignored, without exceptions or force-added files.

Preserve other contributors' in-progress changes. When working concurrently,
reread the artifact policy before writing docs or staging files.

LitchiSim is an open-source research simulator built on Newton/Warp. Prefer
small, explicit implementations and reproducible experiments. Reuse existing
runtime and CLI paths; add abstractions or compatibility handling only for a
current requirement. Fail clearly at input/capability boundaries.

## Simulation development

**Register each physical task once.** Before adding a demo, search the CLI
index, gallery and Ego clip mapping by object, action and success condition.
Keep one owning package, public task ID and gallery entry. Put camera views,
hands, tools, controllers, training presets and successive attempts under
that owner. Shared utilities and legacy aliases must stay out of discovery
and the gallery. See [task ownership](demos/MANIPULATION.md#one-entry-per-task).

For open-ended environment development, the coordinator normally gives three
independent researchers the same goal and different starting ideas. Each owns
a complete solution in its own checkout. Use the LitchiHarness research
command or equivalent isolated client sessions when available. A researcher
already assigned a direction works directly in its own checkout without
starting another team. Use the supplied run output directory (LITCHI_OUTPUT
when set) for experiments. A focused fix can go straight to implementation.

Inspect Git status, relevant instructions and the code that runs the scene.
At the start of each demo task, the agent leading the work searches the
current checkout for the required physical response before delegating or
implementing it. Use English terms for the material, load and predicted
response with `litchisim solver search <terms>`. Read candidate notes with
`litchisim solver show <id>` and inspect the linked code. Search the code
directly if no note matches. For a file-only worker, run
`litchisim solver export <new-directory>` and include the generated
`agent.txt` instructions in the handoff. See [Find existing mechanisms](src/litchisim/engine/backend/custom/README.md#find-existing-mechanisms).
Trace a candidate from a demo's default configuration to the active code.
Reuse applicable implementations and identify any missing response.
A demo can add zero or more solvers.
Before assigning or retaining a separate solver ID, show the independent
physical prediction, how it transfers to another setup and how to verify
it outside the full demo. Count coupled stages once under their parent.
Keep candidates and task-specific behavior out of solver totals.
Include a `Solver scope` section in each registered demo's README. Trace
the default path, including native-only cases. Update the evidence and
limits when the implementation or default configuration changes.
Do not maintain a central list of solvers or the demos that use them.

Researchers may change the scene, solver, control strategy and approach.
Keep the user goal, physical validity and final evaluation independent of the
candidate. Start with a cheap check of the earliest failure. When sweeping,
deduplicate equivalent physical inputs and defer downstream variations until
the relevant stage is reached. If results no longer distinguish explanations,
change approach or return the negative finding. Local probes can be headless.
No per-trial write-up, parameter inventory, approval or video is required.

The coordinator compares useful changes on matching inputs and checks the
integrated candidate. Run the affected shared regressions and native checks
at that point. Reserve the full solver benchmarks and comparison films below
for the final solver candidate. Early probes can use small batches, short
windows and the most relevant consumer.

## Parallel solver performance

For final acceptance of a new or modified custom solver, measure steady-state throughput at
**4096 independent environments** and at one environment. Use intermediate
sizes such as 64 and 512 to locate scaling limits. Report valid environment
steps per second (environments times measured steps divided by synchronized
wall seconds), batch latency and peak memory. If 4096 cannot run, report the
attempted size, measured limit, cause and largest successful run. Do not
extrapolate a result.

Follow the [benchmark protocol](benchmarks/README.md). Compare the current
implementation and candidate on matched inputs and hardware. Identify device
changes separately. Check physics against a reference, environment isolation
and reset, then run a consuming demo end to end. Label solver-only measurements
and complete scene timings separately. Keep commands, hardware, measurements
and exceptions in the ignored Harness run tree.

Production solver execution must stay on the GPU, including the single-world
case. Keep dynamic state, contact, integration and state-dependent control
and feedback on the selected CUDA device between steps. Fail explicitly on
an unsupported device. Reserve CPU solvers for explicit offline references.
Prepare static inputs at setup and read back only at declared observation,
recording and verification boundaries. Check host transfers in both
directions from the first integrated step, after reset and in steady state.
Include conditional solver flags and sparse metadata. Document the scope
of each check and profile transfers separately from throughput.

For final solver verification, run every affected demo through its real entry
point and controller. Record complete pre-change and candidate episodes from
independent simulations. Match inputs, seeds, assets, camera, timing and
render settings. Review synchronized frames, compare trajectories, events
and task metrics, and disclose any precision change or visible discrepancy.
Verify task success per world at the end of complete parallel episodes.
A short contact window measures throughput only. Report failed worlds
and the worst case, preserving the original acceptance criteria.
Show the developer playable before/after video with the two sides identified
outside the image. A standalone solver test alone cannot establish acceptance.

## Read for the task

| Work | Context |
| --- | --- |
| Setup or entry points | [Getting started](README.md#getting-started), [CLI](src/litchisim/cli/) |
| Cross-component design or physical facade | [Architecture](ARCHITECTURE.md) |
| Solver, runner, frontend, or demo | [Engine](src/litchisim/engine/), [custom mechanisms](src/litchisim/engine/backend/custom/), [consuming demos](demos/README.md) |
| Creating a scene from Ego video | [First layout, scale, camera and materials](demos/MANIPULATION.md#build-the-scene-from-ego-video) · [Index a clip and use calibration](demos/special/ego_workbench/README.md#start-with-a-new-video) |
| Sensors | [Sensor contracts](src/litchisim/sensor/README.md) |
| Existing RL or external tasks | [RL runtime](src/litchisim/rl/), [ManiSkill](src/litchisim/external/maniskill/README.md), [RoboTwin](src/litchisim/external/robotwin/README.md) |
| Demo iteration or gallery | [Demo review and presentation](#demo-review-and-presentation), [render a demo](README.md#render-a-demo) |
| Documentation | [Working agreement](#working-agreement) and the README for the affected component |

Read the sections relevant to the task. Verify planned capabilities against the implementation.

Backends own physics and do not import frontends. Asset preparation exchanges
explicit artifacts with simulation; external model dependencies stay at their adapters.
Keep task-specific behavior beside its demo until there is a shared need.
LitchiSim must not depend on LitChiMimic. Consult the architecture overview and the relevant implementation for detailed contracts.

## Demo review and presentation

Use OVRTX by default for presentation. Show a playable preview of the
selected result at handoff or when requested. Add or replace a README showcase
only after explicit approval of that preview. Frame the task motion and contact
region, and keep captions and diagnostics out of the video. Use the same short
English task name in the gallery and task README. Store the approved MP4 and
GIF in `media/demos/` with a matching lowercase, hyphenated filename stem.
Preserve the three-column gallery and show only the category below each title.

## Setup and verification

Run simulator commands from the `LitchiSim/` directory. Python 3.11, `pyproject.toml`, and
`uv.lock` define the maintained environment; use `uv sync --locked` for
setup and select optional extras only for the task. See README before syncing
an environment with manually installed extras.

Check syntax, discovery, ignore rules and assets at integration. Start with
the [local checks](CONTRIBUTING.md#before-submitting). Keep outputs in the Harness run
directory. Run `git diff --check` on the integrated changes. Physics changes also need a bounded
headless smoke when the required runtime/assets are available. Report skips
and distinguish contract checks, native sensor kernels, simulation, training
and measured task success.

## Working agreement

Inspect `git status --short` and preserve unrelated work. Complete authorized
implementation and relevant verification; ask only for a material missing
choice or new authority. Sustained training and remote writes require task
authority. Do not push without an explicit request.

Keep tracked documentation in English and change it only for lasting features,
fixes, usage or contracts. Record run-specific hardware/results and temporary
test scripts under ignored LitchiHarness output using explicit output paths.
Preserve source revisions and license/attribution when reusing code or assets.
Put versioned demo artwork in `data/runtime/` and register each payload and
its consuming demos in `data/asset_manifest.json`.
Do not recursively or bulk-delete files or remove directories automatically;
delete at most one explicitly identified file per operation.
