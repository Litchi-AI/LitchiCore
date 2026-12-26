"""Offline conforming volume and interface quadrature for layered rind FEM.

Each surface triangle owns a column of nodes. Tetrahedra within a column
share nodes; neighboring columns communicate through four-point cohesive
quadrature on every common side face. No fracture path is selected.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RindLayer:
    young_modulus_pa: float = 13.e6
    poisson_ratio: float = .3
    density_kg_m3: float = 1100.
    cohesive_stiffness_pa_m: float = 1.e11
    peak_traction_pa: float = 1.e6
    fracture_energy_j_m2: float = 30.

    def __post_init__(self):
        values=np.array(list(vars(self).values()))
        if not np.isfinite(values).all() or not -1.<self.poisson_ratio<.5:
            raise ValueError('finite layer coefficients and admissible Poisson ratio required')
        if any(v<=0 for k,v in vars(self).items() if k!='poisson_ratio'):
            raise ValueError('positive layer coefficients required')
        if 2*self.fracture_energy_j_m2/self.peak_traction_pa<=self.peak_traction_pa/self.cohesive_stiffness_pa_m:
            raise ValueError('cohesive failure opening must exceed elastic opening')


def _incidence(count,rows):
    lists=[[] for _ in range(count)]
    for entity,ids in enumerate(rows):
        for corner,node in enumerate(ids):lists[int(node)].append((entity,corner))
    offsets=np.r_[0,np.cumsum([len(items) for items in lists])].astype(np.int32)
    entries=np.asarray([item for items in lists for item in items],np.int32).reshape(-1,2)
    return offsets,entries


def layered_columns(positions,faces,materials):
    """Build positive tetrahedra and actual thickness-face quadrature.

``positions[k, vertex]`` runs from the outer to inner surface. The supplied
layers must have the same indexed topology and form noninverted triangular
prisms. Invalid geometry raises rather than silently flipping bad cells.
Open surface patches are supported for mechanical coupon verification.
"""
    p=np.asarray(positions,np.float64);f=np.asarray(faces,np.int32);materials=tuple(materials)
    if p.ndim!=3 or p.shape[2]!=3 or len(p)!=len(materials)+1 or not materials:
        raise ValueError('positions must contain one more surface than material layers')
    if f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=p.shape[1] or not np.isfinite(p).all():
        raise ValueError('finite indexed surface triangles required')
    nl=len(materials);stride=3*(nl+1)
    rest=p[:,f].transpose(1,0,2,3).reshape(-1,3)
    node_ids=np.arange(len(rest),dtype=np.int32).reshape(len(f),nl+1,3)
    tetra=[];tet_layer=[];tet_cell=[];cell_first=np.empty((len(f),nl),np.int32)
    incidence={}
    for face,ids in enumerate(f):
        for a,b in ((0,1),(1,2),(2,0)):
            incidence.setdefault(tuple(sorted((int(ids[a]),int(ids[b])))),[]).append(face)
        order=np.argsort(ids)
        surface=p[0,ids[order]];original=p[0,ids]
        normal=np.cross(original[1]-original[0],original[2]-original[0])
        length=np.linalg.norm(normal)
        if length<1e-16:raise ValueError('degenerate outer triangle')
        normal/=length
        reference=np.concatenate([surface,surface-normal*.001])
        pattern=np.array([[0,1,2,5],[0,1,4,5],[0,3,4,5]])
        expected=np.linalg.det((reference[pattern[:,1:]]-reference[pattern[:,:1]]).transpose(0,2,1))
        for layer in range(nl):
            cell_first[face,layer]=len(tetra)
            prism=np.r_[node_ids[face,layer,order],node_ids[face,layer+1,order]]
            for local,sign in zip(pattern,np.sign(expected)):
                tet=prism[local].copy()
                # Flip only the predetermined reference orientation, never
                # use abs(det) to disguise an inverted generated prism.
                if sign<0:tet[[1,2]]=tet[[2,1]]
                points=rest[tet];det=np.linalg.det((points[1:]-points[0]).T)
                if det<=1e-20:raise ValueError(f'inverted/degenerate layer prism at face {face}, layer {layer}')
                tetra.append(tet);tet_layer.append(layer);tet_cell.append(face)
    tetra=np.asarray(tetra,np.int32);tet_layer=np.asarray(tet_layer,np.int32)
    points=rest[tetra];Dm=(points[:,1:]-points[:,:1]).transpose(0,2,1);volume=np.linalg.det(Dm)/6.
    inverse=np.linalg.inv(Dm);gradients=np.concatenate([-inverse.sum(1)[:,None,:],inverse],axis=1)
    density=np.array([materials[k].density_kg_m3 for k in tet_layer])
    mass=np.bincount(tetra.ravel(),weights=np.repeat(volume*density/4,4),minlength=len(rest))
    if np.any(mass<=0):raise ValueError('every volume node must carry positive mass')
    mu=[];lam=[]
    for layer in tet_layer:
        m=materials[layer];mu.append(m.young_modulus_pa/(2*(1+m.poisson_ratio)))
        lam.append(m.young_modulus_pa*m.poisson_ratio/((1+m.poisson_ratio)*(1-2*m.poisson_ratio)))
    if any(len(rows)>2 for rows in incidence.values()):raise ValueError('nonmanifold surface edge')
    internal=[(edge,rows) for edge,rows in sorted(incidence.items()) if len(rows)==2]
    quad_ids=[];weights=[];areas=[];normals=[];elements=[];q_layer=[];q_edge=[];quad_faces=[]
    g=1/np.sqrt(3.)
    for edge,((va,vb),(left,right)) in enumerate(internal):
        ia=[int(np.flatnonzero(f[left]==v)[0]) for v in (va,vb)]
        ib=[int(np.flatnonzero(f[right]==v)[0]) for v in (va,vb)]
        across=p[0,f[right]].mean(0)-p[0,f[left]].mean(0)
        for layer in range(nl):
            a=node_ids[left];b=node_ids[right]
            left_ids=np.array([a[layer,ia[0]],a[layer,ia[1]],a[layer+1,ia[1]],a[layer+1,ia[0]]])
            right_ids=np.array([b[layer,ib[0]],b[layer,ib[1]],b[layer+1,ib[1]],b[layer+1,ib[0]]])
            np.testing.assert_array_equal(rest[left_ids],rest[right_ids])
            quad_faces.append(np.r_[left_ids,right_ids]);corners=rest[left_ids]
            for xi in (-g,g):
                for eta in (-g,g):
                    N=.25*np.array([(1-xi)*(1-eta),(1+xi)*(1-eta),(1+xi)*(1+eta),(1-xi)*(1+eta)])
                    dx=.25*np.array([-(1-eta),1-eta,1+eta,-(1+eta)])
                    dy=.25*np.array([-(1-xi),-(1+xi),1+xi,1-xi])
                    normal=np.cross(dx@corners,dy@corners);area=np.linalg.norm(normal)
                    if area<=1e-16:raise ValueError('degenerate cohesive quadrature')
                    normal/=area
                    if normal@across<0:normal=-normal
                    quad_ids.append(np.r_[left_ids,right_ids]);weights.append(N);areas.append(area);normals.append(normal)
                    elements.append([cell_first[left,layer],cell_first[right,layer]])
                    q_layer.append(layer);q_edge.append(edge)
    quad_ids=np.asarray(quad_ids,np.int32).reshape(-1,8)
    tetra_offsets,tetra_entries=_incidence(len(rest),tetra)
    cohesive_offsets,cohesive_entries=_incidence(len(rest),quad_ids)
    outer=node_ids[:,0];inner=node_ids[:,-1]
    outer_area=np.linalg.norm(np.cross(rest[outer[:,1]]-rest[outer[:,0]],rest[outer[:,2]]-rest[outer[:,0]]),axis=1)/2
    inner_area=np.linalg.norm(np.cross(rest[inner[:,1]]-rest[inner[:,0]],rest[inner[:,2]]-rest[inner[:,0]]),axis=1)/2
    substrate_area=np.zeros(len(rest));substrate_normal=np.zeros_like(rest)
    substrate_area[inner.ravel()]=np.repeat(inner_area/3,3)
    directions=(p[0,f]-p[-1,f]).reshape(-1,3);directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    substrate_normal[inner.ravel()]=directions
    contact_ids=np.repeat(outer,3,axis=0)
    contact_weights=np.tile(np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]]),(len(f),1))
    contact_offsets,contact_entries=_incidence(len(rest),contact_ids)
    return dict(rest=rest,tetra=tetra,gradients=gradients,volume=volume,mass=mass,mu=np.array(mu),lam=np.array(lam),
        tet_layer=tet_layer,tet_cell=np.asarray(tet_cell,np.int32),tetra_offsets=tetra_offsets,tetra_entries=tetra_entries,
        cohesive_ids=quad_ids,cohesive_weights=np.asarray(weights).reshape(-1,4),cohesive_area=np.asarray(areas),
        cohesive_normals=np.asarray(normals).reshape(-1,3),cohesive_elements=np.asarray(elements,np.int32).reshape(-1,2),
        cohesive_layer=np.asarray(q_layer,np.int32),cohesive_edge=np.asarray(q_edge,np.int32),
        cohesive_offsets=cohesive_offsets,cohesive_entries=cohesive_entries,
        quad_faces=np.asarray(quad_faces,np.int32).reshape(-1,8),edge_faces=np.asarray([r for _,r in internal],np.int32).reshape(-1,2),
        substrate_area=substrate_area,substrate_normal=substrate_normal,outer_faces=outer,inner_faces=inner[:,::-1],
        contact_ids=contact_ids,contact_weights=contact_weights,contact_area=np.repeat(outer_area/3,3),
        contact_offsets=contact_offsets,contact_entries=contact_entries,node_ids=node_ids,materials=materials)
