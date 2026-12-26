"""Feature-preserving radial sampling for the layered FEM experiment.

No convex envelope is used. Homothetic inner surfaces are an explicit
geometric hypothesis, not measured biological layer boundaries.
"""
from pathlib import Path
import numpy as np
import trimesh

from .fracture_assets import FaceLocalRenderBinding


def load_layered_scan(directory,*,subdivisions=4,thickness_m=.0007,fractions=(.5,.5)):
    if type(subdivisions)!=int or not 1<=subdivisions<=6:raise ValueError('integer subdivisions from 1 to 6 required')
    if not np.isfinite(thickness_m):raise ValueError('finite thickness required')
    directory=Path(directory);path=directory/'repaired-outer-surface.npz'
    if not path.exists():raise FileNotFoundError(f'{path}: prepare the CC0 reference asset cache before running layered_scan')
    arrays=np.load(path);source=trimesh.Trimesh(arrays['vertices'],arrays['faces'],process=False)
    if not source.is_watertight or not source.is_winding_consistent:raise ValueError('closed oriented outer reference required')
    center=source.center_mass
    if not source.contains([center])[0]:raise ValueError('reference center must be inside the fruit')
    sphere=trimesh.creation.icosphere(subdivisions=int(subdivisions),radius=1.)
    hits,rays,_=source.ray.intersects_location(np.tile(center,(len(sphere.vertices),1)),sphere.vertices,multiple_hits=True)
    radius=np.zeros(len(sphere.vertices));np.maximum.at(radius,rays,np.linalg.norm(hits-center,axis=1))
    if np.any(radius<=0.):raise ValueError('source outer radial envelope must cover every sampling direction')
    outer=sphere.vertices*radius[:,None]
    fractions=np.asarray(fractions,float)
    if not np.isfinite(fractions).all() or np.any(fractions<=0.) or not np.isclose(fractions.sum(),1.):raise ValueError('positive layer fractions must sum to one')
    total=float(thickness_m)/radius.mean()
    if not 0.<total<.2:raise ValueError('positive mean radial thickness below 20% of mean radius required')
    scales=1.-total*np.r_[0.,np.cumsum(fractions)];positions=scales[:,None,None]*outer[None,:,:]
    physical=trimesh.Trimesh(outer,sphere.faces,process=False)
    distance=trimesh.proximity.closest_point(source,outer+center)[1]
    reverse_distance=trimesh.proximity.closest_point(physical,source.vertices-center)[1]
    normal_thickness=np.einsum('ij,ij->i',(positions[0,sphere.faces]-positions[-1,sphere.faces]).mean(1),physical.face_normals)
    if np.min(normal_thickness)<=0.:raise ValueError('radial layers must have positive normal thickness')
    # Keep original render geometry, UV seams and textures independent of the
    # discretization. Tiny original scan holes remain a visual asset issue;
    # the mechanical outer surface above is closed.
    visual_scene=trimesh.load_scene(directory/'asset/food_lychee_01_2k.gltf')
    transform,name=visual_scene.graph[visual_scene.graph.nodes_geometry[0]]
    visual=visual_scene.geometry[name].copy();visual.apply_transform(transform)
    vertices=visual.vertices-center;unique,first,inverse=np.unique(vertices,axis=0,return_index=True,return_inverse=True)
    render_vertices=vertices[first];render_faces=inverse[visual.faces]
    binding=FaceLocalRenderBinding(outer,sphere.faces,render_vertices,render_faces)
    material=dict(texture=str(directory/'asset/textures/food_lychee_01_diff_2k.jpg'),
        normal_texture=str(directory/'asset/textures/food_lychee_01_nor_gl_2k.jpg'),
        roughness_texture=str(directory/'asset/textures/food_lychee_01_rough_2k.jpg'),roughness=1.,metallic=0.)
    return dict(positions=positions,faces=sphere.faces,outer=outer,center_source=center,
        render_vertices=render_vertices,render_faces=render_faces,uv=visual.visual.uv[visual.faces].reshape(-1,2),
        binding=binding,material=material,
        provenance=dict(source='https://polyhaven.com/a/food_lychee_01',author='Oliver Harries',license='CC0'),
        geometry_diagnostics=dict(physical_triangles=len(sphere.faces),outer_sample_error_max_m=float(distance.max()),
            source_to_physical_p95_m=float(np.quantile(reverse_distance,.95)),source_to_physical_max_m=float(reverse_distance.max()),
            mean_radial_thickness_m=float(thickness_m),normal_thickness_min_m=float(normal_thickness.min()),
            normal_thickness_max_m=float(normal_thickness.max()),
            expected_volume_m3=float(physical.volume*(1.-scales[-1]**3)),
            inner_surface_assumption='homothetic radial layers; not measured tissue thickness',
            visual_original_holes='original source topology retained for its original UV; mechanical surface closed'))
