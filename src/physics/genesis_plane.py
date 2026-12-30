"""Apply the Genesis grid contact law to a stationary horizontal plane.

The plane has a fixed normal and zero velocity. Friction acts on tangential
grid velocity during contact. Genesis integrates the material points and
propagates gradients through the MPM update.
"""
import quadrants as qd
import genesis as gs
from genesis.engine.couplers.legacy_coupler import LegacyCoupler
from genesis.utils import array_class


@qd.data_oriented
class FixedPlaneCoupler(LegacyCoupler):
    def __init__(self, simulator, options, floor_z, friction):
        super().__init__(simulator, options)
        self.floor_z = float(floor_z)
        self.friction = float(friction)

    @qd.func
    def _func_collide_with_rigid(self, f, pos_world, vel, mass, i_b,
        geoms_state: array_class.GeomsState, geoms_info: array_class.GeomsInfo,
        links_state: array_class.LinksState, rigid_global_info: array_class.RigidGlobalInfo,
        sdf_info: array_class.SDFInfo, collider_static_config: qd.template()):
        # Genesis uses softness 0.002 m, zero restitution and an influence cutoff of 0.1.
        influence = qd.min(qd.exp(-(pos_world[2]-self.floor_z)/.002),1.)
        if influence > .1 and vel[2] < 0:
            tangent = qd.Vector([vel[0],vel[1],0.])
            norm = tangent.norm(gs.EPS)
            tangent = tangent/norm*qd.max(0.,norm+vel[2]*self.friction)
            vel = tangent*influence+vel*(1.-influence)
        return vel
