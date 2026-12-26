# Upstream provenance and license

This task is a clean-room LitchiSim implementation of the observable behavior
of RoboTwin's `adjust_bottle` task. The authoritative upstream inputs inspected
for this port are:

- RoboTwin source repository: <https://github.com/RoboTwin-Platform/RoboTwin>
- source revision: `30954692d06ba7e89f7a6b76064f4062c488fa81`
- task source: `envs/adjust_bottle.py`
- Aloha configuration: `assets/embodiments/aloha-agilex/config.yml`
- asset dataset: <https://huggingface.co/datasets/TianxingChen/RoboTwin2.0>
- validated asset revision: `c3c12827316b3db0e44a523a3c1c2c6d9d75d42e`

The local bring-up used the official Aloha file snapshot
`d513175169bcdcdb6ddf3de08f10cddc55ad91f1` plus collision STL files from the
validated asset revision above. The object files were all taken from the
validated asset revision. No third-party assets are committed to LitchiSim.

RoboTwin source and the RoboTwin2.0 Hugging Face dataset declare the MIT
License. Copyright notice from the upstream repository: Copyright (c) 2025
Tianxing Chen. See the upstream repository and dataset for their complete
license texts and any asset-specific notices.
