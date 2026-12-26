# Physical implementation provenance

The physical construction and Newton state/control routines adapt
`mimickit/engines/newton_asset_builders.py` and `newton_engine.py` from
LitChiMimic revision `3c8e285e48d465a6926485d13315f06ad3b1b6a1`.
LitChiMimic derives from Apache-2.0 MimicKit revision
`2ed1e6c093bb0829f55d33cb4f7a1731cfe6cb69`.

Retained upstream notice: Copyright 2025, Xue Bin Peng.
The accompanying [LICENSE](LICENSE) applies to the adapted source; this notice
does not assign a project-wide license to unrelated LitchiSim modules.

The adaptation separates typed construction and physical capabilities from
framework/task semantics. It does not include robot or task assets, whose
licenses and provenance remain independent.
