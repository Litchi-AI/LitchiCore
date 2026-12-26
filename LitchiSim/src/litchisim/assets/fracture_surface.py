"""Transport textured render triangles across a fracturing surface."""
import numpy as np
import trimesh

from litchisim.assets.portable_scene import surface_normals


class FaceLocalRenderBinding:
    """Each render triangle belongs to exactly one physical triangle.

All three render corners use that owner's affine tangents and normal offset.
Optional damage-aware stitching preserves intact local connections and splits
the display only where physical connections fail.
Original per-corner UVs remain unchanged. Rest reconstruction is exact up to
float precision; this is not a promise of exact high-resolution crack paths.
"""
    def __init__(self,physics_vertices,physics_faces,render_vertices,render_faces):
        p=np.asarray(physics_vertices,dtype=np.float64);f=np.asarray(physics_faces,dtype=np.int32)
        self.render_faces=np.asarray(render_faces,dtype=np.int32)
        high=np.asarray(render_vertices,dtype=np.float64)[self.render_faces]
        mesh=trimesh.Trimesh(p,f,process=False)
        _,_,self.owner=trimesh.proximity.closest_point(mesh,high.mean(1))
        rest=p[f];e1=rest[:,1]-rest[:,0];e2=rest[:,2]-rest[:,0]
        normal=np.cross(e1,e2);normal/=np.linalg.norm(normal,axis=1,keepdims=True)
        basis=np.stack([e1,e2,normal],axis=2);self.inverse=np.linalg.inv(basis)
        self.coefficients=np.einsum('fij,fkj->fki',self.inverse[self.owner],high-rest[self.owner,:1])
        self.normals=surface_normals(np.asarray(render_vertices),self.render_faces)[self.render_faces]
        incidence={}
        for face,ids in enumerate(self.render_faces):
            for a,b in ((0,1),(1,2),(2,0)):
                incidence.setdefault(tuple(sorted((int(ids[a]),int(ids[b])))),[]).append((face,a,b))
        # Render corners sharing a source vertex must remain continuous while
        # their local physical connection is intact. Global component IDs are
        # insufficient: an open crack can have two lips in the same component.
        physical_incidence={}
        for face,ids in enumerate(f):
            for a,b in ((0,1),(1,2),(2,0)):
                physical_incidence.setdefault(tuple(sorted((int(ids[a]),int(ids[b])))),[]).append(face)
        self.physical_edges=[rows for _,rows in sorted(physical_incidence.items()) if len(rows)==2]
        neighbors=[[] for _ in f]
        for edge,(a,b) in enumerate(self.physical_edges):
            neighbors[a].append((b,edge));neighbors[b].append((a,edge))
        path_cache={}
        def local_path(a,b):
            key=tuple(sorted((int(a),int(b))))
            if key not in path_cache:
                from collections import deque
                queue=deque([(key[0],())]);seen={key[0]}
                while queue:
                    face,path=queue.popleft()
                    if face==key[1]:path_cache[key]=path;break
                    for other,edge in neighbors[face]:
                        if other not in seen:seen.add(other);queue.append((other,path+(edge,)))
                else:raise ValueError('render boundary spans disconnected physical surfaces')
            return path_cache[key]
        joins=[];paths=[];walls=[];wall_connections=[]
        for key,rows in incidence.items():
            if len(rows)!=2:continue
            left,right=rows[0][0],rows[1][0]
            connection=len(paths);paths.append(local_path(self.owner[left],self.owner[right]))
            for identity in key:
                joins.append((3*left+int(np.flatnonzero(self.render_faces[left]==identity)[0]),
                              3*right+int(np.flatnonzero(self.render_faces[right]==identity)[0]),connection))
            if self.owner[left]!=self.owner[right]:
                for face,a,b in rows:walls.append((3*face+a,3*face+b));wall_connections.append(connection)
        self.joins=np.asarray(joins,dtype=np.int32);self.paths=paths
        self.wall_pairs=np.asarray(walls,dtype=np.int32).reshape(-1,2)
        self.wall_connections=np.asarray(wall_connections,dtype=np.int32)
        self.wall_active=np.ones(len(walls),dtype=bool)
        self.weights=np.repeat(np.linalg.norm(np.cross(high[:,1]-high[:,0],high[:,2]-high[:,0]),axis=1),3)
        self._cached_broken=None;self._labels=None

    def evaluate(self,particle_corners,broken_edges=None, *, rest_offsets=None):
        triangles=np.asarray(particle_corners,dtype=np.float64).reshape(-1,3,3)
        e1=triangles[:,1]-triangles[:,0];e2=triangles[:,2]-triangles[:,0]
        n=np.cross(e1,e2);area=np.linalg.norm(n,axis=1,keepdims=True)
        if np.any(area<1e-14):raise ValueError('collapsed physics triangle in rind render binding')
        n/=area;basis=np.stack([e1,e2,n],axis=2)
        points=triangles[self.owner,:1]+np.einsum('fij,fkj->fki',basis[self.owner],self.coefficients)
        deformation=basis@self.inverse
        inner = None
        if rest_offsets is not None:
            offsets = np.asarray(rest_offsets)
            if offsets.shape != points.shape:
                raise ValueError("one rest-space offset per render corner required")
            inner = (points + np.einsum("fij,fkj->fki",deformation[self.owner],offsets)).reshape(-1,3)
        normals=np.einsum('fij,fkj->fki',np.linalg.inv(deformation[self.owner]).transpose(0,2,1),self.normals)
        normals/=np.maximum(np.linalg.norm(normals,axis=2,keepdims=True),1e-15)
        points=points.reshape(-1,3);normals=normals.reshape(-1,3)
        if broken_edges is not None:
            broken=np.asarray(broken_edges,dtype=bool)
            if broken.shape!=(len(self.physical_edges),):raise ValueError('one broken flag per physical edge required')
            if self._cached_broken is None or not np.array_equal(broken,self._cached_broken):
                from scipy.sparse import coo_matrix
                from scipy.sparse.csgraph import connected_components
                connected=np.array([not np.any(broken[list(path)]) for path in self.paths])
                selected=self.joins[connected[self.joins[:,2]],:2]
                graph=coo_matrix((np.ones(2*len(selected)),
                    (np.r_[selected[:,0],selected[:,1]],np.r_[selected[:,1],selected[:,0]])),shape=(len(points),len(points)))
                _,self._labels=connected_components(graph,directed=False)
                self.wall_active=~connected[self.wall_connections]
                self._cached_broken=broken.copy()
            # This stitches only intact local connections, never the two lips
            # of a fully failed cohesive interface. UVs are not averaged.
            labels=self._labels;weight=np.bincount(labels,weights=self.weights)
            points=np.stack([np.bincount(labels,weights=self.weights*points[:,axis])/weight for axis in range(3)],axis=1)[labels]
            normals=np.stack([np.bincount(labels,weights=self.weights*normals[:,axis])/weight for axis in range(3)],axis=1)[labels]
            if inner is not None:
                inner = np.stack([np.bincount(labels,weights=self.weights*inner[:,axis])/weight
                                  for axis in range(3)],axis=1)[labels]
            normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
        else:
            self.wall_active = np.ones(len(self.wall_pairs), dtype=bool)
            self._cached_broken = None
        result = points.astype(np.float32), normals.astype(np.float32)
        return result if inner is None else (*result, inner.astype(np.float32))

    def layer_normals(self, points, fallback):
        """Average geometric normals only across surviving material connections."""
        tri = np.asarray(points).reshape(-1,3,3)
        crosses = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
        corners = np.repeat(crosses, 3, axis=0)
        labels = self._labels if self._cached_broken is not None else self.render_faces.ravel()
        summed = np.stack([np.bincount(labels, weights=col) for col in corners.T], axis=1)
        summed /= np.maximum(np.linalg.norm(summed,axis=1,keepdims=True), 1.e-15)
        result = summed[labels]
        return np.where(np.linalg.norm(result,axis=1,keepdims=True) > .5, result, fallback).astype(np.float32)

    def walls(self,outer,normals,thickness):
        return self.walls_between(outer, outer-thickness*normals)

    def walls_between(self,outer,inner):
        a,b=self.wall_pairs.T
        first=outer[a];second=outer[b];inside_first=inner[a];inside_second=inner[b]
        triangles=np.stack([first,inside_first,inside_second,first,inside_second,second],axis=1)
        # Fixed allocation for the frontend: intact boundaries have zero-area
        # walls instead of a visible grid of artificial cut surfaces.
        triangles[~self.wall_active]=first[~self.wall_active,None,:]
        return triangles.reshape(-1,3).astype(np.float32)
