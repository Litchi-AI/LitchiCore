"""UV-mapped dry soybean glyphs for the MPM material-point replay.

The physical quadrature radius is independent of these display dimensions.
These glyphs do not introduce discrete rigid-body rolling or contact.
"""
import bpy
import numpy as np

SOYBEAN_DIMENSIONS_M = (0.0066, 0.0056, 0.0046)


def make_soybean_mesh(output):
    """Create shared ellipsoid geometry and packed, reproducible PBR skin maps."""
    width, height = 512, 256
    u, v = np.meshgrid((np.arange(width)+.5)/width, (np.arange(height)+.5)/height)
    # Periodic skin variation avoids the longitude seam. The hilum lies on
    # the +X equator and has an elongated brown rim and pale central slit.
    noise = (.48*np.sin(2*np.pi*(17*u+3*v)) + .28*np.cos(2*np.pi*(31*u-11*v))
             + .16*np.sin(2*np.pi*(83*u+37*v)) + .08*np.cos(2*np.pi*(137*u-59*v)))
    noise *= np.sin(np.pi*v)**2
    du = (u-.5+.5) % 1.-.5
    ellipse = np.sqrt((du/.022)**2+((v-.5)/.095)**2)
    rim = 1./(1.+np.exp(np.clip((ellipse-1.)*28,-60,60)))
    slit = np.exp(-((du/.0045)**2+((v-.5)/.067)**8))
    color = np.stack([.76+.012*noise, .57+.010*noise, .28+.007*noise],axis=-1)
    brown = np.array([.23,.095,.026])
    color = color*(1-rim[...,None])+brown*rim[...,None]
    color = color*(1-.55*slit[...,None])+np.array([.58,.35,.13])*.55*slit[...,None]
    roughness = np.clip(.52+.04*noise+.09*rim, .4,.68)
    material = bpy.data.materials.new('Soybean_DrySkin_Hilum')
    material.use_nodes = True
    nodes=material.node_tree.nodes;links=material.node_tree.links
    shader=nodes.get('Principled BSDF');shader.inputs['Metallic'].default_value=0.
    shader.inputs['IOR'].default_value=1.45
    for name,values,space,target in [('soybean_basecolor',color,'sRGB','Base Color'),
                                     ('soybean_roughness',np.repeat(roughness[...,None],3,axis=-1),'Non-Color','Roughness')]:
        image=bpy.data.images.new(name,width=width,height=height,alpha=True)
        image.colorspace_settings.name=space
        rgba=np.concatenate((values,np.ones((height,width,1))),axis=-1).astype(np.float32)
        image.pixels.foreach_set(rgba.ravel());image.filepath_raw=str(output/(name+'.png'))
        image.file_format='PNG';image.save();image.pack()
        node=nodes.new('ShaderNodeTexImage');node.image=image;node.interpolation='Linear'
        links.new(node.outputs['Color'],shader.inputs[target])
    material.diffuse_color=(.76,.57,.28,1.)
    latitude, longitude = 16, 24
    verts = [(0., 0., SOYBEAN_DIMENSIONS_M[2]/2)]
    for j in range(1, latitude):
        phi = np.pi*j/latitude
        for k in range(longitude):
            theta = 2*np.pi*(k/longitude-.5)
            xyz = np.array([np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi)])
            indentation = 1.-.018*np.exp(-((theta/.15)**2+((phi-np.pi/2)/.30)**2))
            verts.append(tuple(xyz*np.array(SOYBEAN_DIMENSIONS_M)*.5*indentation))
    south = len(verts)
    verts.append((0., 0., -SOYBEAN_DIMENSIONS_M[2]/2))
    faces, face_uvs = [], []
    def vertex(j, k):
        return 1+(j-1)*longitude+k % longitude
    for k in range(longitude):
        u0, u1 = k/longitude, (k+1)/longitude
        faces.append((0, vertex(1,k), vertex(1,k+1)))
        face_uvs.append((((u0+u1)/2,1.), (u0,1.-1/latitude), (u1,1.-1/latitude)))
        for j in range(1,latitude-1):
            faces.append((vertex(j,k), vertex(j+1,k), vertex(j+1,k+1), vertex(j,k+1)))
            face_uvs.append(((u0,1.-j/latitude), (u0,1.-(j+1)/latitude),
                             (u1,1.-(j+1)/latitude), (u1,1.-j/latitude)))
        faces.append((vertex(latitude-1,k), south, vertex(latitude-1,k+1)))
        face_uvs.append(((u0,1/latitude), ((u0+u1)/2,0.), (u1,1/latitude)))
    mesh = bpy.data.meshes.new('Soybean_6p6x5p6x4p6mm')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(material)
    uv = mesh.uv_layers.new(name='SoybeanUV')
    for polygon, coordinates in zip(mesh.polygons, face_uvs):
        polygon.use_smooth = True
        for loop, coordinate in zip(polygon.loop_indices, coordinates):
            uv.data[loop].uv = coordinate
    return mesh


def make_soybean_meshes(output):
    """Share 32 fixed rest orientations; animation still follows material frames."""
    from mathutils import Quaternion
    base = make_soybean_mesh(output)
    meshes = [base]
    coordinates = np.array([v.co for v in base.vertices])
    rng = np.random.default_rng(20261008)
    for index in range(1, 32):
        quaternion = rng.normal(size=4)
        quaternion /= np.linalg.norm(quaternion)
        rotation = np.array(Quaternion(quaternion).to_matrix())
        mesh = base.copy()
        mesh.name = f'SoybeanRest_{index:02d}'
        mesh.vertices.foreach_set('co', (coordinates @ rotation.T).ravel())
        mesh.update()
        meshes.append(mesh)
    return meshes
