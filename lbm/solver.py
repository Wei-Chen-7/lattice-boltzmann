"""A vectorised D2Q9 BGK Lattice Boltzmann solver.

The solver advances a single relaxation time (BGK) lattice Boltzmann equation::

    f_i(x + c_i, t + 1) = f_i(x, t) - omega * (f_i - f_i^eq) + S_i

where ``omega = 1 / tau`` is the relaxation rate, ``f_i^eq`` is the discrete
Maxwell-Boltzmann equilibrium and ``S_i`` is an optional Guo body-force term.

The implementation is fully vectorised: collision is an array expression and
streaming is one periodic shift per discrete velocity, done with slice copies.
There are no per-cell Python loops in the hot path.

Boundary conditions
--------------------
* ``solid`` mask     -- full-way bounce-back, used for the channel walls and the
                        immersed obstacle (no-slip).
* ``inlet_outlet``   -- a Zou/He velocity inlet on the left wall and a
                        zero-gradient (Neumann) outflow on the right wall.  When
                        disabled the x-direction is periodic.
* the y-direction is always periodic (walls, if any, are part of ``solid``).
"""

import numpy as np

from .lattice import (
    C, CX, CY, W, OPP, LEFT, RIGHT, CENTER_X, CS2, NQ, equilibrium,
)

# (cx, cy) as rows of floats, so that ``_C_ROWS @ f`` is the momentum.
_C_ROWS = C.T.astype(float)

# (destination, source) slices of a periodic shift by c along one axis.
_SHIFT = {
    0: ((slice(None), slice(None)),),
    1: ((slice(1, None), slice(None, -1)), (slice(0, 1), slice(-1, None))),
    -1: ((slice(None, -1), slice(1, None)), (slice(-1, None), slice(0, 1))),
}

# The same for all nine directions: ``new[dst] = old[src]`` streams one block.
_STREAM = [
    ((i, dst_x, dst_y), (i, src_x, src_y))
    for i in range(NQ)
    for dst_x, src_x in _SHIFT[int(CX[i])]
    for dst_y, src_y in _SHIFT[int(CY[i])]
]


class LatticeBoltzmann:
    """D2Q9 BGK solver on a regular ``nx`` by ``ny`` grid.

    Parameters
    ----------
    nx, ny : int
        Grid dimensions (x is the streamwise direction).
    tau : float
        BGK relaxation time.  The kinematic viscosity is ``nu = cs^2 (tau-0.5)``.
        Must be > 0.5 for a positive viscosity.
    solid : ndarray of bool, shape (nx, ny), optional
        Bounce-back (no-slip) nodes: channel walls and/or an obstacle.
    force : (2,) array-like, optional
        Constant body force per unit volume (Fx, Fy), applied with the Guo
        forcing scheme.  Used to drive Poiseuille flow.
    inlet_velocity : ndarray, shape (2, ny), or (2,) array-like, optional
        Prescribed inlet velocity (ux, uy) on the left wall.  Supplying this
        switches on the inlet/outlet boundary conditions; otherwise x is
        periodic.
    rho0 : float, optional
        Initial (and reference) density.
    """

    def __init__(self, nx, ny, tau, solid=None, force=(0.0, 0.0),
                 inlet_velocity=None, rho0=1.0):
        if tau <= 0.5:
            raise ValueError("tau must be > 0.5 for a positive viscosity")
        self.nx = int(nx)
        self.ny = int(ny)
        self.tau = float(tau)
        self.omega = 1.0 / self.tau
        self.nu = CS2 * (self.tau - 0.5)
        self.rho0 = float(rho0)
        self.time = 0

        self.force = np.asarray(force, dtype=float)
        self.has_force = bool(np.any(self.force != 0.0))

        if solid is None:
            self.solid = np.zeros((self.nx, self.ny), dtype=bool)
        else:
            self.solid = np.asarray(solid, dtype=bool)
            if self.solid.shape != (self.nx, self.ny):
                raise ValueError("solid mask must have shape (nx, ny)")
        self.has_solid = bool(self.solid.any())

        # Inlet / outlet configuration.
        self.inlet_outlet = inlet_velocity is not None
        if self.inlet_outlet:
            inlet_velocity = np.asarray(inlet_velocity, dtype=float)
            if inlet_velocity.shape == (2,):
                inlet_velocity = np.repeat(inlet_velocity[:, None], self.ny, axis=1)
            if inlet_velocity.shape != (2, self.ny):
                raise ValueError("inlet_velocity must have shape (2,) or (2, ny)")
            self.inlet_u = inlet_velocity
        else:
            self.inlet_u = None

        # Pre-compute the boundary links for the momentum-exchange force: for
        # each moving direction i, the fluid nodes whose neighbour in direction
        # i is solid.  The obstacle geometry is fixed, so this is done once.
        self.force_on_solid = np.zeros(2)
        if self.has_solid:
            fluid = ~self.solid
            self._link_masks = [
                fluid & np.roll(self.solid, (-CX[i], -CY[i]), axis=(0, 1))
                for i in range(1, NQ)
            ]
        else:
            self._link_masks = None

        # Initialise populations at equilibrium.
        rho = np.full((self.nx, self.ny), self.rho0)
        u0 = np.zeros((2, self.nx, self.ny))
        if self.inlet_outlet:
            u0[:] = self.inlet_u[:, None, :]
        self.f = equilibrium(rho, u0)

    # ------------------------------------------------------------------ #
    # Macroscopic quantities
    # ------------------------------------------------------------------ #
    def macroscopic(self):
        """Return the density ``rho`` (nx, ny) and velocity ``u`` (2, nx, ny).

        The half-force correction of the Guo scheme is included so that ``u`` is
        the physical fluid velocity.

        With an inlet/outlet, the populations entering through the first and
        last columns are only filled in during :meth:`step`.  They are filled in
        on a copy here, so this returns what the next :meth:`step` would.
        """
        f = self.f
        if self.inlet_outlet:
            f = f.copy()
            f[LEFT, -1, :] = f[LEFT, -2, :]
        return self._moments(f)

    def _moments(self, f):
        """``rho`` and ``u`` of ``f``, whose outflow column is already filled."""
        rho = f.sum(axis=0)
        u = (_C_ROWS @ f.reshape(NQ, -1)).reshape(2, self.nx, self.ny)
        if self.has_force:
            u += 0.5 * self.force[:, None, None]
        u /= rho
        # Inlet: prescribe velocity, recover density from Zou/He.
        if self.inlet_outlet:
            u[:, 0, :] = self.inlet_u
            rho[0, :] = (1.0 / (1.0 - u[0, 0, :])) * (
                f[CENTER_X, 0, :].sum(axis=0) + 2.0 * f[LEFT, 0, :].sum(axis=0)
            )
        return rho, u

    # ------------------------------------------------------------------ #
    # Guo forcing source term
    # ------------------------------------------------------------------ #
    def _guo_source(self, u):
        """Guo (2002) body-force source term S_i, shape (9, nx, ny)."""
        F = self.force
        c_dot_f = (F @ _C_ROWS)[:, None, None]
        u_dot_f = F[0] * u[0] + F[1] * u[1]
        # S_i ~ F . [ (c_i - u)/cs^2 + (c_i.u) c_i / cs^4 ]
        s = (_C_ROWS.T @ u.reshape(2, -1)).reshape(NQ, self.nx, self.ny)
        s *= c_dot_f / CS2 ** 2
        s += c_dot_f / CS2
        s -= u_dot_f / CS2
        prefactor = 1.0 - 0.5 * self.omega             # (1 - 1/(2 tau))
        s *= prefactor * W[:, None, None]
        return s

    # ------------------------------------------------------------------ #
    # One time step
    # ------------------------------------------------------------------ #
    def step(self):
        """Advance the simulation by one lattice time step.

        Returns the (rho, u) used for the collision, so callers can probe the
        flow without recomputing the moments.
        """
        f = self.f

        # 1. Outflow: zero-gradient on the left-going populations at the right.
        if self.inlet_outlet:
            f[LEFT, -1, :] = f[LEFT, -2, :]

        # 2. Macroscopic moments (half-force correction, prescribed inlet).
        rho, u = self._moments(f)

        # 3. Equilibrium.
        feq = equilibrium(rho, u)

        # 4. Inlet: fill the unknown (right-going) populations.  Zou/He as a
        #    non-equilibrium bounce-back keeps it simple and vectorised.
        if self.inlet_outlet:
            f[RIGHT, 0, :] = (
                feq[RIGHT, 0, :] + f[OPP[RIGHT], 0, :] - feq[OPP[RIGHT], 0, :]
            )

        # 5. BGK collision (+ Guo forcing): fout = f - omega * (f - feq), reusing
        #    the memory of feq, which is not needed any more.
        fout = np.subtract(f, feq, out=feq)
        fout *= self.omega
        np.subtract(f, fout, out=fout)
        if self.has_force:
            fout += self._guo_source(u)

        # 6. Bounce-back on the solid nodes (no-slip walls / obstacle).
        if self.has_solid:
            # Momentum-exchange force on the obstacle, from the post-collision
            # populations heading into the wall: F = sum_i 2 c_i fout_i(x_f).
            fx = fy = 0.0
            for idx, i in enumerate(range(1, NQ)):
                amount = fout[i][self._link_masks[idx]].sum()
                fx += 2.0 * CX[i] * amount
                fy += 2.0 * CY[i] * amount
            self.force_on_solid = np.array([fx, fy])

            nodes = np.flatnonzero(self.solid)
            fout.reshape(NQ, -1)[:, nodes] = f.reshape(NQ, -1)[:, nodes][OPP]

        # 7. Streaming: shift each population along its velocity.
        fnew = np.empty_like(fout)
        for dst, src in _STREAM:
            fnew[dst] = fout[src]

        self.f = fnew
        self.time += 1
        return rho, u

    def run(self, steps):
        """Run ``steps`` time steps and return the final (rho, u)."""
        rho = u = None
        for _ in range(steps):
            rho, u = self.step()
        if rho is None:
            rho, u = self.macroscopic()
        return rho, u
