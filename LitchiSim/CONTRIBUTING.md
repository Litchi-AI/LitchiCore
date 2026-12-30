# Contributing to LitchiSim

Run the commands below from `LitchiSim/`. You can contribute without a GPU. Check a task guide against its CLI entry,
improve a confusing setup step, or report what happens at a particular frame.
If you have a physics change in mind, start with a scene where you can observe its effect.

## Report a problem

[Open an issue](https://github.com/Litchi-AI/LitchiCore/issues/new) with a short description
of the expected and observed behavior. A useful report includes the demo name, commit,
command, configuration overrides and first frame or time where something looks wrong.
For GPU issues, include your OS, GPU, driver and Python version. Remove private paths and data.

For example, if the [chalkboard](demos/laboratory/board_wipe/README.md) looks unchanged,
check which asset pack and configuration you loaded.

```bash
uv run --locked litchisim demo show board-wipe
uv run --locked litchisim demo assets board-wipe --verify
```

## Make a change

1. Fork the repository, create a branch from `main` and follow [setup](README.md#getting-started).
2. Find a small example in the [demo index](demos/README.md). Each row links to the task guide
   and its default YAML. Offer additional presets through `--config` on the same CLI entry.
3. Keep the change focused. Explain the behavior it affects, how to reproduce it, and what
   you verified. Say which checks still need a GPU or external assets.
4. Open a pull request with the command you used. For a visible change, include a short
   recording or a link to one. For a documentation change, check the rendered page and links.

### Add a scene

Prototype under [`demos/tmp/`](demos/README.md#local-prototypes). Read the
[manipulation guide](demos/MANIPULATION.md) and [solver definition and reuse rules](src/litchisim/engine/backend/custom/README.md#solver-identity-and-reuse)
before adding physics. Use [`litchisim solver search`](src/litchisim/engine/backend/custom/README.md#find-existing-mechanisms)
to find the physical response you need and `litchisim solver show <id>` to locate its implementation.
Trace a candidate through a demo's default configuration and check its limits.
For each proposed solver, describe the response, a second setup that can use
the same code and a check that runs without the scene. Apply the
[counting rules](src/litchisim/engine/backend/custom/README.md#choose-the-unit-to-count)
to existing claims too. Reusing existing solvers can cover the whole task.

For a tracked demo, place the implementation in its application directory, keep the
configuration under `configs/` and register [runtime assets and their sources](data/README.md).
Document the physical model, limits, checks and launch commands in the task README.
In `## Solver scope`, link the default path and identify which physical
predictions it reuses or introduces. If the engine supplies all the physics,
say which engine features the scene uses. Label optional paths separately.
Keep scene-specific models and choreography in the demo. Move a mechanism
to the backend when sharing it serves a concrete need.

For a new or modified custom solver, follow the [benchmark protocol](benchmarks/README.md)
and [GPU requirements](AGENTS.md#parallel-solver-performance). Measure one and 4096 independent
environments, report any capacity limit and compare complete episodes in the consuming
demos with matched inputs. Include the before and after videos with the two sides
identified outside the image.

### Update the gallery

The [interactive gallery](gallery/index.html) runs directly from a clone. Open `gallery/index.html`
in your browser. It reads a local catalog and the existing MP4s. The
[Markdown gallery](gallery/README.md) works on GitHub.

The [generator](gallery/build.py) reads the CLI registry, configuration paths and task headings.
Run it after adding a demo, changing its title or editing the film collections.

```bash
python gallery/build.py
python gallery/build.py --check
```

Review the featured films in the [LitchiSim README](README.md), the index in `demos/README.md` and the generated
`gallery/README.md` and `gallery/catalog.js`. Commit any changes with the scene. Local prototypes stay out
of the public listing. Each public CLI entry needs one distinct approved film. Add the entry and film together.

For a film, follow the [preview approval process](AGENTS.md#demo-review-and-presentation).
Keep the approved GIF and MP4 in `media/demos/` with the same lowercase, hyphenated filename stem
derived from the task title. Choose a clear frame from the approved clip and save it as
`gallery/posters/<stem>.webp`. Add its CLI name and a short observation to `FILMS` in the generator.
To feature a film on the homepage, update `FEATURED` in the same file and rerun the generator.
That order also sets the first films in the interactive gallery.
Check that the preview opens the right recording and that the title opens the right guide.

## Before submitting

Run these CPU checks from the LitchiSim directory.

```bash
git diff --check
uv run --locked litchisim demo list
uv run --locked litchisim solver list
uv run --locked python gallery/build.py --check
```

For physics changes, check a bounded headless run and the complete affected demo.
Keep recordings, logs and one-off experiments outside tracked source. Preserve third-party
license notices, source revisions and attribution. The [contributor instructions](AGENTS.md)
cover repository layout, local-only directories and review conventions.

## Keep the solver scaling chart up to date

From the LitchiCore root run `python LitchiSim/gallery/solver_scaling.py`.
Use `--check` to check the committed SVG without modifying it. The main
branch workflow runs the same generator after each push. Neither command
needs GPU packages, recordings or LFS assets.

The two totals come from CLI discovery. The curve uses
[solver_usage.csv](gallery/solver_usage.csv) in integration order. Append a
row for a new demo and list the space-separated solver IDs verified on
its default path. Leave the second column empty for a reviewed demo that
uses no registered solver. An unreviewed demo counts toward the total
immediately. The chart reports pending reviews and stops the line at the
last reviewed demo. Retired demos and solver IDs drop out automatically.
Update the row when changing the default preset or its physical mechanisms.
A solver available only through an alternate preset still counts in the
inventory. It contributes to the curve once a default path uses it.

Partial reuse counts when the demo runs a solver's physical operator.
For example, `jianbing` uses air drag from `thin_film_dynamics` on the
egg surface. It does not run the full film integrator.
