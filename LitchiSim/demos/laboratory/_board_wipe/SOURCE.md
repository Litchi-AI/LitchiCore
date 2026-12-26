# Board-wipe source and attribution

The two board-wiping demos adapt the chalkboard and whiteboard examples from
`jedward225/ALE-R`, including the contact-driven
medium fields, writing, gripper, wipe plan and procedural appearance.
The referenced commits are authored by Scott Gao; retain credit to the
ALE-R contributors when reusing the port.

The pinned upstream reference snapshots are:

- `chalkboard-rt`: `5bfaf333f34aa50aadfbfed9f9f1783c67277e53`,
  `examples/chalkboard/`.
- `whiteboard`: `957fd8065f628a0c9e40103fc93726cf0fcaa721`,
  `examples/whiteboard/`.

[`sources.json`](sources.json) records the SHA-256 of each referenced source
file, including the PD gripper and contact-pair helpers. These are upstream
reference snapshots for the maintained port, not a claim that all current
files are byte-for-byte copies. LitchiSim moves configuration into YAML,
uses `DemoSetup` and frontend snapshots, shares the medium-field setup, and
replaces the Isaac Sim live stage with OVRTX bundle capture.

The LitchiSim project maintainer confirmed permission to reuse this
contributed code in LitchiSim. The referenced upstream trees have no
standalone license declaration; this records that project-specific
permission without assigning a license to the entire ALE-R repository.
No external reference videos or Isaac Sim assets are bundled by these demos.
