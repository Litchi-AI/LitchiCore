# Sharpa Wave MJCF

`left_sharpa_wave_with_flange.xml` and `right_sharpa_wave_with_flange.xml` are unmodified copies (kept outside an
`assets/` directory, which the repository stores in Git LFS) of
`wave_01/{left,right}_sharpa_wave/*_with_flange.xml` from <https://github.com/sharpa-robotics/sharpa-urdf-usd-xml>,
revision `6eea427eb24189519f32b9f21674cd534d3f973c` (Apache-2.0, see
`data/runtime/robots/sharpa_wave_official/LICENSE.txt`). The repo's own copies are Git LFS pointers on the box;
`hands.py` loads these and resolves the meshes from `data/runtime/`.
