"""Still objects on the coffee bar. All pieces outside the Panda's y sweep."""
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx import solids


def counter_tools(pieces):
    # A folded bar towel on the near side and a small drip tray at the back.
    centre = (.238, -.249, .035)
    turn = Rotation.from_euler('z', -6, degrees=True).as_matrix()
    for i in range(3):
        layer = solids.rounded_box((.203, .142, .004), (.001*i, -.001*i, .002+.004*i), .0018)
        pieces['linen'].append(layer.moved(centre, turn))
    x, y = np.linspace(-.10, .10, 100), np.linspace(-.07, .07, 88)
    u, v = np.meshgrid(x, y)
    folds = .0025*np.cos(71*u+4*v)*np.sin(32*v+11*u)**2 + .0005*np.cos(230*v-10*u)
    cloth = solids.height_field(x, y, .0151+folds)
    pieces['linen'].append(cloth.moved(centre, turn))
    for sign in [-1, 1]:
        pieces['linen'].append(solids.tube(cloth.v.reshape(len(y), len(x), 3)[::sign, 0 if sign<0 else -1],
                                           .0017).moved(centre, turn))
    tray = (.626, .265, .035)
    pieces['graphite'].append(solids.rounded_box((.197, .175, .012), (0,0,.006), .004).moved(tray))
    for x in np.arange(-.091, .094, .009):
        pieces['steel'].append(solids.rounded_box((.005, .166, .004), (x,0,.014)).moved(tray))
    for x, y, h in [(.607, .292, .100), (.674, .225, .085)]:
        profile = [(0,0),(.025,0),(.028,.002),(.029,.007),(.035,h-.002),(.0348,h),
                   (.0337,h+.0008),(.0327,h),(.027,.012),(.024,.009),(0,.009)]
        pieces['glass'].append(solids.lathe(profile, sections=72).moved((x,y,.051)))


def machine(pieces):
    # Four low steel feet on rubber pads span the counter (43 mm) to the chassis (52 mm).
    for x in (-.429, -.117):
        for y in (.440, .702):
            pieces['rubber'].append(solids.rounded_box((.084, .052, .003), (x, y, .0445), .001))
            pieces['steel'].append(solids.rounded_box((.086, .053, .006), (x, y, .049), .0015))

    def front(name, centre, profile):
        turn = Rotation.from_euler('x', 90, degrees=True).as_matrix()
        pieces[name].append(solids.lathe(np.array(profile)/1000, sections=56).moved(centre, turn))

    front('graphite', (-.273,.405,.345), [(0,0),(29,0),(29,9),(26,12),(0,12)])
    front('steel', (-.273,.394,.345), [(0,0),(26,0),(25,4),(0,4)])
    front('porcelain', (-.273,.389,.345), [(0,0),(22,0),(22,1),(0,1)])
    for a in np.linspace(-2.25, 2.25, 17):
        d = np.array([np.sin(a), 0., np.cos(a)])
        pieces['rubber'].append(solids.tube([(-.273,.387,.345)+d*r for r in (.016,.020)], .0006))
    pieces['rubber'].append(solids.tube([(-.273,.386,.345),(-.282,.386,.356)], .001))
    for x in (-.453, -.094):
        front('rubber', (x,.407,.337), [(0,0),(14,0),(14,15),(17,19),(17,28),(14,31),(0,31)])
        front('steel', (x,.378,.337), [(0,0),(11,0),(11,3),(0,3)])
        pieces['steel'].append(solids.tube([(x,.453,.289),(x,.453,.252),(x+.025,.427,.216),
                                           (x+.025,.418,.211),(x+.025,.383,.147)], .004))
    # The outlet and a hanging service loop sit against the backsplash.
    pieces['porcelain'].append(solids.rounded_box((.082,.014,.085), (.126,.777,.192), .004))
    front('graphite', (.126,.773,.19), [(0,0),(20,0),(21,9),(16,17),(13,29),(0,29)])
    a = np.linspace(0., 1., 42)
    cord = np.c_[.126+.057*np.sin(1.31*np.pi*a)-.176*a**3, .747-.106*a,
                 .19-.12*np.sin(2.02*a)+.01*a**2]
    pieces['rubber'].append(solids.tube(cord, .0045))
