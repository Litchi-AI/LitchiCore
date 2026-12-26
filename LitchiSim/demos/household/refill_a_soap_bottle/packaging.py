"""Amber pump packaging with a printed paper label and knurled screw closure."""
from math import cos, sin, tau
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def label_texture():
    paper = Image.new("RGB", (384, 448), (232, 222, 193))
    d = ImageDraw.Draw(paper)
    def font(size):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()
    ink = (43, 64, 52)
    d.rounded_rectangle((14, 14, 369, 433), 8, outline=ink, width=4)
    for y, text, size in [(61,"BOTANICAL",24),(145,"HAND",61),(217,"WASH",61),(323,"REFILL SERIES",22),(365,"180 mL",18)]:
        d.text((192,y), text, font=font(size), fill=ink, anchor="mm")
    d.line((82,289,302,289),fill=ink,width=3)
    return np.asarray(paper)


def pump_finish(spec):
    donor = spec.body("donor")
    donor_geom = spec.geom("donor_glass")
    donor_geom.rgba = [.31,.135,.050,1.]
    spec.geom("label").rgba[3] = 0.
    decor = dict(contype=0,conaffinity=0,mass=0.)
    donor.add_geom(name="front_label", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[0.,-.0385,.082],size=[.021,.0019,.027],**decor)
    for i in range(32):
        a = tau*i/32
        donor.add_geom(name=f"collar_rib_{i}",type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                       pos=[.0198*cos(a),.0198*sin(a),.161],size=[.0008,.0075,0.],
                       rgba=[.18,.19,.17,1.],**decor)
    for name in ("screw_collar","pump_pad","spout","nozzle"):
        spec.geom(name).rgba=[.16,.17,.15,1.]
    for i,shade in enumerate(([.42,.48,.40,1.],[.58,.47,.29,1.])):
        spec.geom(f"spare_cap_{i}").rgba=shade
