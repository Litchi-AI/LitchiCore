"""Opt-in, instance-local finalized GIMP CSR prefix restriction.

The array transformation is unchanged from local experimental candidate SHA
7addcb04500ff2558ed9e5b179625d8fb581637c8b4c8747940009444168b009.
This limits exposed capacity; it does not identify the corrupting writer or
repair an in-range evaluation-map corruption. No global FEM/package patch.
"""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
from types import MethodType
import tempfile


def verify_bound_sources():
    """Check actual imported modules against the bundled reviewed source hashes."""
    binding = json.loads(Path(__file__).with_name("quadrature_source_binding.json").read_text())
    checks = []
    for item in binding["required_sources"]:
        module = importlib.import_module(item["module"])
        path = Path(module.__file__).resolve()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != item["sha256"]:
            raise RuntimeError(f"Valid CSR prefix source mismatch: {path}: {actual} != {item['sha256']}")
        checks.append({"module": item["module"], "path": str(path), "sha256": actual})
    return checks


def validate_valid_csr_prefix_config(fluid):
    """Validate before asset/model construction; false keeps the legacy path."""
    enabled = fluid.get("valid_csr_prefix", False)
    if type(enabled) is not bool:
        raise ValueError("fluid.valid_csr_prefix must be a boolean")
    if enabled:
        if fluid.get("integration_scheme", "gimp") != "gimp":
            raise ValueError("fluid.valid_csr_prefix requires integration_scheme: gimp")
        path = fluid.get("valid_csr_prefix_audit_directory")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("enabled fluid.valid_csr_prefix requires an explicit valid_csr_prefix_audit_directory")
    return enabled


def restrict_finalized_csr_prefix(pic):
    """Apply one validated pic-local range change; uses existing array views only.

    Pure Python interface permits fake-array tests without importing Warp. Native
    array-view semantics are bound to reviewed warp._src.types.array.__getitem__.
    """
    import numpy as np
    if type(pic).__name__ != 'PicQuadrature':
        raise TypeError(f'Unreviewed quadrature type: {type(pic).__name__}')
    if not pic._use_domain_element_indices:
        raise ValueError('Candidate currently restricted to domain-indexed PicQuadrature')
    if hasattr(pic, '_valid_csr_prefix_original_buffers'):
        raise RuntimeError('Candidate already applied to this quadrature')
    # At this call site no device arg/map value should yet have been cached.
    occupied_caches = [k for k,v in vars(pic).items() if k.endswith('_arg_value_cache') and v]
    if occupied_caches:
        raise RuntimeError(f'Quadrature caches already populated: {occupied_caches}')
    offsets = pic._cell_particle_offsets.numpy().copy()
    if offsets.ndim != 1 or offsets.size == 0 or offsets.dtype != np.int32:
        raise ValueError('Expected nonempty one-dimensional int32 CSR offsets')
    names = ('_cell_particle_indices', '_cell_particle_coords', '_cell_particle_fraction')
    old = tuple(getattr(pic, k) for k in names)
    capacity = int(old[0].shape[0])
    if any(tuple(a.shape) != (capacity,) for a in old):
        raise ValueError('Finalized CSR array shapes are inconsistent')
    if int(offsets[0]) != 0 or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError('CSR offsets must start at zero and be monotone')
    end = int(offsets[-1])
    if not 0 <= end <= capacity:
        raise ValueError(f'CSR end outside array capacity: {end}, {capacity}')
    unique_before = int(pic._unique_point_count)
    if int(pic.total_point_count()) != unique_before:
        raise ValueError('Unexpected total_point_count behavior')
    # Retain explicit owners before exposing any views. Slicing itself also
    # retains its original array in _ref in the reviewed Warp implementation.
    pic._valid_csr_prefix_original_buffers = (pic._cell_particle_offsets, *old)
    new = tuple(a if end == capacity else a[:end] for a in old)
    for name, a in zip(names, new):
        setattr(pic, name, a)
    if int(pic.evaluation_point_count()) != end:
        raise RuntimeError('Reviewed evaluation_point_count contract no longer holds')
    if int(pic._unique_point_count) != unique_before or int(pic.total_point_count()) != unique_before:
        raise RuntimeError('Unique physical particle count unexpectedly changed')
    return {'original_capacity': capacity, 'valid_csr_count': end,
            'excluded_capacity': capacity-end, 'unique_point_count': unique_before,
            'cache_names_at_entry': occupied_caches,
            'arrays': {name: {'old_ptr': int(a.ptr), 'new_ptr': int(b.ptr),
                       'old_shape': list(a.shape), 'new_shape': list(b.shape),
                       'same_base_pointer': int(a.ptr) == int(b.ptr)}
                       for name,a,b in zip(names,old,new)},
            'offsets_sha256': hashlib.sha256(offsets.tobytes()).hexdigest()}


class ValidCsrPrefix:
    """Install last on one solver; callers must close wrappers in reverse order.

    The original array restriction executes immediately after each finalized
    PicQuadrature is returned and before scratchpad/step consumers see it.
    Streaming audit avoids keeping every substep record in host memory.
    """

    def __init__(self, solver, fluid):
        self.solver = solver
        self.fluid = deepcopy(fluid)
        self.original = None
        self._wrapped = None
        self._stream = None
        self._closed = False
        self._metadata = None

    def install(self):
        if self.original is not None or self._closed:
            raise RuntimeError("Valid CSR prefix handle is already used")
        if not validate_valid_csr_prefix_config(self.fluid):
            raise ValueError("Valid CSR prefix must be explicitly enabled")
        checks = verify_bound_sources()
        from newton.solvers import SolverImplicitMPM
        if type(self.solver) is not SolverImplicitMPM or not self.solver.gimp:
            raise ValueError("Valid CSR prefix requires the exact reviewed GIMP SolverImplicitMPM")
        if "_particles_to_cells" in vars(self.solver):
            raise RuntimeError("Install valid CSR prefix before other instance wrappers")
        directory = Path(self.fluid["valid_csr_prefix_audit_directory"]).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        instance_directory = Path(tempfile.mkdtemp(prefix="instance-", dir=directory))
        path = instance_directory / "steps.jsonl"
        self._metadata_path = instance_directory / "metadata.json"
        binding_path = Path(__file__).with_name("quadrature_source_binding.json")
        binding = json.loads(binding_path.read_text())
        self._metadata = {
            "schema": "litchisim.newton_mpm_pour.valid_csr_prefix/v1",
            "enabled": True, "status": "installed", "constructed_pic_count": 0,
            "excluded_capacity_total": 0, "fluid_config": self.fluid,
            "audit_path": str(path), "instance_directory": str(instance_directory),
            "module_path": str(Path(__file__).resolve()),
            "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "binding_sha256": hashlib.sha256(binding_path.read_bytes()).hexdigest(),
            "origin_candidate_sha256": binding["origin_candidate_sha256"],
            "checked_sources": checks,
            "validation_scope": "Source binding and runtime accounting only; no claim of map validity, numerical stability, or task success.",
        }
        # Do not replace prior evidence, and do not keep output handles on failure.
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("x")
        try:
            with self._metadata_path.open("x") as stream:
                stream.write(json.dumps(self._metadata, indent=2, allow_nan=False)+"\n")
        except BaseException:
            self._stream.close()
            self._stream = None
            raise
        self.original = self.solver._particles_to_cells

        def wrapped(instance, *args, **kwargs):
            pic = self.original(*args, **kwargs)
            row = restrict_finalized_csr_prefix(pic)
            row["step_index"] = self._metadata["constructed_pic_count"]
            self._stream.write(json.dumps(row, allow_nan=False)+"\n")
            self._stream.flush()
            self._metadata["constructed_pic_count"] += 1
            self._metadata["excluded_capacity_total"] += row["excluded_capacity"]
            return pic

        self._wrapped = MethodType(wrapped, self.solver)
        self.solver._particles_to_cells = self._wrapped
        return self

    def snapshot(self):
        return deepcopy(self._metadata)

    def close(self):
        if self._closed:
            return
        if self.original is None:
            return
        # A later diagnostic wrapper must release its reference first. Never
        # clobber a different owner or quietly leave a dangling inner callback.
        if self.solver._particles_to_cells is not self._wrapped:
            raise RuntimeError("Close later solver wrappers before valid CSR prefix")
        del self.solver._particles_to_cells
        self.original = None
        self._closed = True
        self._metadata["status"] = "closed"
        try:
            self._metadata_path.write_text(json.dumps(self._metadata, indent=2, allow_nan=False)+"\n")
        finally:
            self._stream.close()
            self._stream = None
