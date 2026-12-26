"""Analytic cup/table visibility with device-resident physical body poses."""
from __future__ import annotations

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation


@wp.func
def _frustum(origin: wp.vec3d, direction: wp.vec3d, z0: wp.float64, z1: wp.float64,
             r0: wp.float64, r1: wp.float64):
    slope = (r1-r0)/(z1-z0)
    radius = r0+slope*(origin[2]-z0)
    a = direction[0]*direction[0]+direction[1]*direction[1]-(slope*direction[2])*(slope*direction[2])
    b = wp.float64(2.0)*(origin[0]*direction[0]+origin[1]*direction[1]-radius*slope*direction[2])
    c = origin[0]*origin[0]+origin[1]*origin[1]-radius*radius
    discriminant = b*b-wp.float64(4.0)*a*c
    first = wp.float64(wp.inf)
    second = wp.float64(wp.inf)
    if wp.abs(a)>wp.float64(1e-12) and discriminant>=wp.float64(0.0):
        root = wp.sqrt(discriminant)
        first = (-b-root)/(wp.float64(2.0)*a)
        second = (-b+root)/(wp.float64(2.0)*a)
    elif wp.abs(a)<=wp.float64(1e-12) and wp.abs(b)>wp.float64(1e-12):
        first = -c/b
    z = origin[2]+first*direction[2]
    if first<=wp.float64(0.0) or z<z0 or z>z1:
        first = wp.float64(wp.inf)
    z = origin[2]+second*direction[2]
    if second<=wp.float64(0.0) or z<z0 or z>z1:
        second = wp.float64(wp.inf)
    return wp.min(first,second)


@wp.func
def _annulus(origin: wp.vec3d, direction: wp.vec3d, z: wp.float64, inner: wp.float64, outer: wp.float64):
    depth = wp.float64(wp.inf)
    if wp.abs(direction[2])>wp.float64(1e-12):
        depth = (z-origin[2])/direction[2]
        point = origin+depth*direction
        radius2 = point[0]*point[0]+point[1]*point[1]
        if depth<=wp.float64(0.0) or radius2<inner*inner or radius2>outer*outer:
            depth = wp.float64(wp.inf)
    return depth


@wp.kernel
def _depth(body_q: wp.array[wp.transform], source: int, destination: int, external_destination: int,
           fixed_destination: wp.transformd, camera: wp.transformd, intrinsics: wp.vec4d,
           cup: wp.array[wp.float64], table_enabled: int, table_low: wp.vec3d, table_high: wp.vec3d,
           output: wp.array2d[float], record_hits: int,
           cup_id: wp.array2d[int], cup_hit: wp.array2d[wp.vec4]):
    y,x=wp.tid()
    ray=wp.vec3d((wp.float64(x)+wp.float64(.5)-intrinsics[2])/intrinsics[0],
                 (wp.float64(y)+wp.float64(.5)-intrinsics[3])/intrinsics[1],wp.float64(1.0))
    origin_world=wp.transform_get_translation(camera)
    direction_world=wp.transform_vector(camera,ray)
    depth=wp.float64(wp.inf)
    nearest_cup = int(-1)
    hit_position = wp.vec3d(0.0)
    for i in range(2):
        index=source
        if i==1:
            index=destination
        transform=body_q[index]
        pose=wp.transformd(wp.vec3d(wp.transform_get_translation(transform)),wp.normalize(wp.quatd(wp.transform_get_rotation(transform))))
        if i==1 and external_destination==0:
            pose=fixed_destination
        inverse=wp.transform_inverse(pose)
        origin=wp.transform_point(inverse,origin_world)
        direction=wp.transform_vector(inverse,direction_world)
        distance=_frustum(origin,direction,wp.float64(0.0),cup[0],cup[2],cup[3])
        distance=wp.min(distance,_frustum(origin,direction,cup[1],cup[0],cup[4],cup[5]))
        distance=wp.min(distance,_annulus(origin,direction,wp.float64(0.0),wp.float64(0.0),cup[2]))
        distance=wp.min(distance,_annulus(origin,direction,cup[1],wp.float64(0.0),cup[4]))
        distance=wp.min(distance,_annulus(origin,direction,cup[0],cup[5],cup[3]))
        if distance < depth:
            depth = distance
            if record_hits != 0:
                nearest_cup = i
                hit_position = origin + distance * direction
    if table_enabled!=0:
        start=wp.float64(-wp.inf)
        end=wp.float64(wp.inf)
        outside=False
        for axis in range(3):
            if wp.abs(direction_world[axis])<wp.float64(1e-12):
                if origin_world[axis]<table_low[axis] or origin_world[axis]>table_high[axis]:
                    outside=True
            else:
                near=(table_low[axis]-origin_world[axis])/direction_world[axis]
                far=(table_high[axis]-origin_world[axis])/direction_world[axis]
                start=wp.max(start,wp.min(near,far))
                end=wp.min(end,wp.max(near,far))
        if not outside and end>=wp.max(start,wp.float64(0.0)):
            table_depth=end
            if start>wp.float64(0.0):
                table_depth=start
            if table_depth < depth:
                depth=table_depth
                nearest_cup = -1
    output[y,x]=float(depth)
    if record_hits != 0:
        cup_id[y,x] = nearest_cup
        cup_hit[y,x] = wp.vec4(float(hit_position[0]), float(hit_position[1]), float(hit_position[2]), float(depth))


class RigidDepthDevice:
    def __init__(self, camera_config, cup_config, table_config, *, source, destination,
                 external_destination, destination_pose, device, record_cup_hits=False):
        self.device=wp.get_device(device)
        self.camera_config=camera_config
        self.record_cup_hits = bool(record_cup_hits)
        shape = (camera_config.height, camera_config.width) if record_cup_hits else (1, 1)
        self.cup_id = wp.empty(shape, dtype=int, device=self.device)
        self.cup_hit = wp.empty(shape, dtype=wp.vec4, device=self.device)
        self.source,self.destination=source,destination
        self.external_destination=int(external_destination)
        quaternion=Rotation.from_quat(destination_pose[3:]).as_quat()
        self.fixed_destination=wp.transformd(wp.vec3d(*destination_pose[:3]),wp.quatd(*quaternion))
        self.cup=wp.array([cup_config[k] for k in ('height','bottom_thickness','radius_bottom','radius_top','inner_radius_bottom','inner_radius_top')],
                          dtype=wp.float64,device=self.device)
        self.table_enabled=int(table_config.get('enabled',False))
        center=np.asarray(table_config.get('center',(0,0,0)),dtype=float)
        size=np.asarray(table_config.get('size',(0,0,0)),dtype=float)
        self.table_low,self.table_high=wp.vec3d(*(center-size/2)),wp.vec3d(*(center+size/2))

    def update(self, body_q, world_from_camera, output):
        if body_q.dtype!=wp.transform or body_q.device!=self.device or output.device!=self.device:
            raise ValueError('occlusion poses and output must use the observer device')
        matrix=np.asarray(world_from_camera,dtype=np.float64)
        quaternion=Rotation.from_matrix(matrix[:3,:3]).as_quat()
        camera=wp.transformd(wp.vec3d(*matrix[:3,3]),wp.quatd(*quaternion))
        c=self.camera_config
        wp.launch(_depth,output.shape,inputs=[body_q,self.source,self.destination,self.external_destination,
            self.fixed_destination,camera,wp.vec4d(c.fx,c.fy,c.cx,c.cy),self.cup,self.table_enabled,
            self.table_low,self.table_high,output,int(self.record_cup_hits),self.cup_id,self.cup_hit],device=self.device)
        return output
