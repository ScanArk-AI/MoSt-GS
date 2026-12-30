"""Integrate differentiable MPM trajectories in Genesis with fixed material parameters."""
import importlib.metadata
from types import SimpleNamespace

import numpy as np
import torch


class GenesisMPMBridge:
    def __init__(self, canonical, config, requires_grad=False):
        import genesis as gs

        self.gs = gs
        self.config = config
        self.canonical = canonical
        self.requires_grad = requires_grad
        options = config["genesis"]
        gs.init(backend=gs.cuda if options["backend"] == "cuda" else gs.cpu,
                precision="32", logging_level="warning", seed=config["training"]["seed"])
        fps, dt = config["scene"]["fps"], config["physics"]["dt"]
        substeps = round(1 / fps / dt)
        if substeps < 1 or not np.isclose(substeps * dt, 1 / fps):
            raise ValueError("Genesis substep dt must divide the observation interval")
        # PBS spacing controls sample placement. Genesis uses particle_size
        # cubed for the reference volume, so derive it from V0 / N.
        spacing = float(canonical.volume0[0, 0].item() ** (1 / 3))
        expected_volume = canonical.volume0.new_full(canonical.volume0.shape, spacing ** 3)
        if not torch.allclose(canonical.volume0, expected_volume, rtol=1e-5):
            raise ValueError("Genesis PointCloud bridge requires uniform reference volumes")
        if not torch.allclose(canonical.mass, canonical.volume0 * config["material"]["rho"], rtol=1e-5):
            raise ValueError("Particle mass/volume differs from the configured material density")
        self.scene = gs.Scene(show_viewer=False,
                              sim_options=gs.options.SimOptions(dt=1 / fps, substeps=substeps,
                                  substeps_local=substeps, gravity=tuple(config["physics"]["gravity"]),
                                  requires_grad=requires_grad),
                              mpm_options=gs.options.MPMOptions(particle_size=spacing,
                                  grid_density=options["grid_density"], lower_bound=tuple(options["lower_bound"]),
                                  upper_bound=tuple(options["upper_bound"])))
        if 'floor_z' in config['physics']:
            self.scene.add_entity(
                morph=gs.morphs.Plane(pos=(0., 0., config['physics']['floor_z']), visualization=False),
                material=gs.materials.Rigid(coup_friction=config['physics']['friction']))
            from .genesis_plane import FixedPlaneCoupler
            self.scene.sim._coupler = FixedPlaneCoupler(self.scene.sim, self.scene.sim.coupler_options,
                config['physics']['floor_z'], config['physics']['friction'])
        m = config["material"]
        model = m["model"]
        if model != "corotation":
            raise ValueError(f"Unsupported Genesis MPM elastic model: {model}")
        self.entity = self.scene.add_entity(
            morph=gs.morphs.PointCloud(points=canonical.xyz0.detach().cpu().numpy()),
            material=gs.materials.MPM.Elastic(mu=m["mu"], lam=m["lambda"], rho=m["rho"], model=model))
        self.scene.build()
        if requires_grad and 'floor_z' in config['physics']:
            rigid = self.scene.sim.rigid_solver
            if rigid.n_dofs == 0:
                # The stationary plane has no degrees of freedom. Differentiate
                # the contact response and MPM update with the plane held fixed.
                rigid.substep_pre_coupling_grad = lambda f: None
        initial = self.entity.get_state()
        actual = initial.pos[0].detach().cpu().numpy()
        if actual.shape != tuple(canonical.xyz0.shape) or not np.allclose(actual, canonical.xyz0.cpu().numpy(), atol=1e-6):
            raise ValueError("Genesis PointCloud changed particle order or positions; persistent IDs cannot be assigned")
        self.info = dict(package_version=importlib.metadata.version("genesis-world"), source_file=gs.__file__,
                         engine="genesis_mpm", model=model, requires_grad=requires_grad,
                         backend=options["backend"], dt=dt, substeps=substeps,
                         fps=fps, gravity=config["physics"]["gravity"], material=dict(m),
                         particle_size_m=spacing, material_gradients=False,
                         reference_volume_m3=float(self.scene.sim.mpm_solver.particle_volume_real))
        if 'floor_z' in config['physics']:
            self.info['fixed_plane'] = dict(z=config['physics']['floor_z'],
                friction=config['physics']['friction'],
                contact='native grid contact formulas specialized to a constant horizontal plane',
                rigid_adjoint='constant zero-DoF plane; contact velocity derivative retained')

    def forward(self, initial_velocity, steps, initial_positions=None):
        """Simulate from release with fixed material parameters and contact conditions.

        The initial positions and velocities specify the release state. Each
        rollout starts with F = I and C = 0. Positions and velocities have shape
        [1, N, 3], and deformation gradients have shape [1, N, 3, 3].
        For differentiable runs, backpropagate before the next scene reset.
        """
        self.scene.reset()
        if initial_positions is not None:
            if initial_positions.shape != self.canonical.xyz0.shape:
                raise ValueError('Initial positions must have the canonical [N,3] shape')
            # Setting positions resets the velocity and deformation state.
            # Apply the release velocity after the positions.
            self.entity.set_position(initial_positions.contiguous())
        self.entity.set_velocity(initial_velocity)
        initial = self.entity.get_state()
        # Genesis applies buffered inputs at the first step. Use the input
        # tensors at release so gradients reach the initial state directly.
        # Subsequent frames use the states returned by the simulator.
        position0 = initial.pos if initial_positions is None else initial_positions[None]
        states = [SimpleNamespace(pos=position0, vel=initial_velocity[None], F=initial.F,
                                  C=initial.C, Jp=initial.Jp)]
        check_boundary = self.config['genesis'].get('check_grid_boundary', False)
        if check_boundary:
            # Account for the 1.5-cell support of quadratic B-splines beyond
            # each particle when checking clearance from the grid boundary.
            padding = self.scene.sim.mpm_solver.boundary_padding + 1.5 / self.config['genesis']['grid_density']
            lower = np.asarray(self.config['genesis']['lower_bound'], dtype=np.float32) + padding
            upper = np.asarray(self.config['genesis']['upper_bound'], dtype=np.float32) - padding
            self.info['last_rollout_minimum_grid_boundary_clearance_m'] = float('inf')
        for _ in range(steps):
            self.scene.step()
            if check_boundary:
                # Check cached substeps for contact with the artificial grid boundary.
                positions = self.scene.sim.mpm_solver.particles.pos.to_numpy().reshape(-1, 3)
                clearance = float(np.minimum(positions.min(0)-lower, upper-positions.max(0)).min())
                if not np.isfinite(clearance):
                    raise FloatingPointError('Nonfinite native substep grid clearance')
                if clearance < 0:
                    raise FloatingPointError('Native MPM interpolation support reaches the artificial grid boundary; enlarge genesis bounds')
                self.info['last_rollout_minimum_grid_boundary_clearance_m'] = min(
                    self.info['last_rollout_minimum_grid_boundary_clearance_m'], clearance + padding)
            states.append(self.entity.get_state())
        return states

    def close(self):
        self.gs.destroy()
