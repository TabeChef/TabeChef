"""Small GPU position-based fluid for fixed source-mesh extraction tests.

No Alloy runtime dependency. Uses a cubic SPH density constraint, static mesh
SDF/ray contact, and XSPH viscosity. Alloy's sph/kernels.py and pressure.py were
read as method references; this is PBF, not its DFSPH solver. Flexible-wall
reaction, fluid mixing and robot coupling are outside this first test.
"""
import math
import numpy as np
import warp as wp


@wp.func
def _w(r: float, h: float):
    q = r/h
    value = float(0.)
    if q < .5:
        value = 6.*q*q*q-6.*q*q+1.
    elif q < 1.:
        value = 2.*(1.-q)*(1.-q)*(1.-q)
    return 8.*value/(wp.pi*h*h*h)


@wp.func
def _grad(r: wp.vec3, h: float):
    length = wp.length(r)
    result = wp.vec3(0.)
    q = length/h
    if length > 1.e-9 and q < 1.:
        derivative = -6.*(1.-q)*(1.-q)
        if q < .5:
            derivative = 18.*q*q-12.*q
        result = r*(8.*derivative/(wp.pi*h*h*h*h*length))
    return result


@wp.func
def _wall_fraction(d: float, h: float):
    """Cubic SPH half-space integral and derivative, normalized to 1/2 at a wall."""
    y = wp.clamp(d/h, 0., 1.)
    y2 = y*y
    integral = float(0.)
    projected = float(0.)
    if y <= .5:
        integral = y*(1.4+y2*(-8./3.+y2*(4.8-3.2*y)))
        projected = 1.4+y2*(-8.+y2*(24.-19.2*y))
    else:
        integral = -1./30.+y*(1.6+y2*(-16./3.+y*(8.+y*(-4.8+y*16./15.))))
        projected = 1.6+y2*(-16.+y*(32.+y*(-24.+6.4*y)))
    return wp.vec2(wp.max(0., .5-integral), -wp.max(0., projected)/h)


@wp.func
def _wall(mesh: wp.uint64, p: wp.vec3, plane_z: float, search: float):
    distance = p[2]-plane_z
    normal = wp.vec3(0., 0., 1.)
    query = wp.mesh_query_point_sign_normal(mesh, p, search)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        delta = p-closest
        length = wp.length(delta)
        signed = length*query.sign
        if signed < distance and length > 1.e-9:
            distance = signed
            normal = delta*(query.sign/length)
    return wp.vec4(normal[0], normal[1], normal[2], distance)


@wp.func
def _project(mesh: wp.uint64, before: wp.vec3, proposed: wp.vec3, radius: float, plane_z: float, h: float):
    point = proposed
    delta = proposed-before
    length = wp.length(delta)
    if length > 1.e-9:
        direction = delta/length
        hit = wp.mesh_query_ray(mesh, before, direction, length)
        if hit.result and wp.dot(direction, hit.normal) < 0.:
            point = before+direction*hit.t+hit.normal*radius
    boundary = _wall(mesh, point, plane_z, 2.*h)
    if boundary[3] < radius:
        point += wp.vec3(boundary[0], boundary[1], boundary[2])*(radius-boundary[3])
    point = wp.vec3(point[0], point[1], wp.max(point[2], plane_z+radius))
    return point


@wp.kernel
def _predict(q: wp.array[wp.vec3], velocity: wp.array[wp.vec3], predicted: wp.array[wp.vec3],
             active: wp.array[int], tick: wp.array[int], start: wp.array[int], enabled: wp.array[int],
             nozzles: wp.array[wp.vec3], normals: wp.array[wp.vec3], dt: float,
             particle_volume: float, flow_rate: float, spacing: float, speed: float, emission_count: int,
             mesh: wp.uint64, plane_z: float, h: float):
    i = wp.tid()
    if i < emission_count and active[i] == 0 and start[0] >= 0 and enabled[0] != 0:
        layer = i//6
        birth = float(layer+1)*6.*particle_volume/flow_rate
        elapsed = float(tick[0]-start[0])*dt
        if elapsed >= birth:
            port = (i//3)%2
            normal = normals[port]
            tangent = wp.normalize(wp.cross(normal, wp.vec3(0., 1., 0.)))
            bitangent = wp.cross(normal, tangent)
            angle = float(i%3)*2.*wp.pi/3.
            offset = (tangent*wp.cos(angle)+bitangent*wp.sin(angle))*(spacing/wp.sqrt(3.))
            q[i] = nozzles[port]+offset
            velocity[i] = normal*speed
            active[i] = 1
    if active[i] != 0:
        velocity[i] += wp.vec3(0., 0., -9.81)*dt
        predicted[i] = _project(mesh, q[i], q[i]+velocity[i]*dt, spacing*.5, plane_z, h)
    else:
        predicted[i] = q[i]


@wp.kernel
def _density(grid: wp.uint64, predicted: wp.array[wp.vec3], active: wp.array[int],
             lam: wp.array[float], ratio: wp.array[float], h: float, volume: float,
             mesh: wp.uint64, plane_z: float):
    i = wp.tid()
    if active[i] == 0:
        lam[i] = 0.; ratio[i] = 0.
        return
    point = predicted[i]
    density = float(0.)
    grad_i = wp.vec3(0.)
    grad_square = float(0.)
    neighbors = wp.hash_grid_query(grid, point, h)
    for j in neighbors:
        if active[j] != 0:
            difference = point-predicted[j]
            density += volume*_w(wp.length(difference), h)
            if j != i:
                g = volume*_grad(difference, h)
                grad_i += g
                grad_square += wp.dot(g, g)
    boundary = _wall(mesh, point, plane_z, h)
    wall = _wall_fraction(boundary[3], h)
    density += wall[0]
    grad_i += wp.vec3(boundary[0], boundary[1], boundary[2])*wall[1]
    denominator = grad_square+wp.dot(grad_i, grad_i)+100.
    lam[i] = -wp.max(density-1., 0.)/denominator
    ratio[i] = density


@wp.kernel
def _correct(grid: wp.uint64, predicted: wp.array[wp.vec3], active: wp.array[int],
             lam: wp.array[float], correction: wp.array[wp.vec3], h: float, volume: float,
             spacing: float, mesh: wp.uint64, plane_z: float):
    i = wp.tid()
    correction[i] = wp.vec3(0.)
    if active[i] == 0:
        return
    point = predicted[i]
    delta = wp.vec3(0.)
    neighbors = wp.hash_grid_query(grid, point, h)
    reference = _w(.3*h, h)
    for j in neighbors:
        if active[j] != 0 and i != j:
            difference = point-predicted[j]
            ratio = _w(wp.length(difference), h)/reference
            tensile = -.001*h*h*ratio*ratio*ratio*ratio
            delta += volume*(lam[i]+lam[j]+tensile)*_grad(difference, h)
    boundary = _wall(mesh, point, plane_z, h)
    wall = _wall_fraction(boundary[3], h)
    delta += lam[i]*wp.vec3(boundary[0], boundary[1], boundary[2])*wall[1]
    length = wp.length(delta)
    if length > .2*spacing:
        delta *= .2*spacing/length
    correction[i] = delta*.8


@wp.kernel
def _apply(predicted: wp.array[wp.vec3], correction: wp.array[wp.vec3], active: wp.array[int],
           mesh: wp.uint64, spacing: float, plane_z: float, h: float):
    i = wp.tid()
    if active[i] != 0:
        predicted[i] = _project(mesh, predicted[i], predicted[i]+correction[i], spacing*.5, plane_z, h)


@wp.kernel
def _velocity(q: wp.array[wp.vec3], predicted: wp.array[wp.vec3], velocity: wp.array[wp.vec3],
              active: wp.array[int], dt: float):
    i = wp.tid()
    if active[i] != 0:
        velocity[i] = (predicted[i]-q[i])/dt
        q[i] = predicted[i]


@wp.kernel
def _viscosity(grid: wp.uint64, q: wp.array[wp.vec3], velocity: wp.array[wp.vec3],
               updated: wp.array[wp.vec3], active: wp.array[int], h: float, volume: float,
               coefficient: float):
    i = wp.tid()
    updated[i] = velocity[i]
    if active[i] == 0:
        return
    delta = wp.vec3(0.)
    neighbors = wp.hash_grid_query(grid, q[i], h)
    for j in neighbors:
        if active[j] != 0 and i != j:
            delta += (velocity[j]-velocity[i])*(volume*_w(wp.length(q[i]-q[j]), h))
    updated[i] = velocity[i]+coefficient*delta


@wp.kernel
def _clock(tick: wp.array[int], start: wp.array[int], enabled: wp.array[int]):
    if enabled[0] != 0 and start[0] < 0:
        start[0] = tick[0]
    tick[0] += 1


class ExtractionFluid:
    """Fixed original cup boundary; pressure/contact remain real GPU computations."""
    def __init__(self, vertices, faces, *, volume_ml=12., spacing=.0015,
                 flow_ml_s=3., speed=.25, dt=1/2400, iterations=4, device='cuda:0', particle_count=None,
                 viscosity=.03):
        if device.startswith('cuda') and not wp.is_cuda_available():
            raise RuntimeError('CUDA requested but unavailable; refusing CPU fallback')
        self.device = wp.get_device(device)
        self.spacing, self.dt, self.h = spacing, dt, 2.*spacing
        self.volume = spacing**3
        self.viscosity = viscosity
        self.rate, self.speed, self.iterations = flow_ml_s*1e-6, speed, iterations
        self.count = int(particle_count) if particle_count is not None else max(6, int(round(volume_ml*1e-6/self.volume/6))*6)
        if self.count <= 0:raise ValueError("Fluid requires a positive particle count")
        self.emission_count = self.count
        self.mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=self.device),
                            indices=wp.array(faces.ravel(), dtype=wp.int32, device=self.device))
        initial = np.column_stack([100.+np.arange(self.count)*.01, np.full(self.count, 100.), np.full(self.count, 100.)])
        self.q = wp.array(initial.astype(np.float32), dtype=wp.vec3, device=self.device)
        self.predicted = wp.clone(self.q)
        self.velocity = wp.zeros(self.count, dtype=wp.vec3, device=self.device)
        self.updated_velocity = wp.zeros_like(self.velocity)
        self.correction = wp.zeros_like(self.velocity)
        self.active = wp.zeros(self.count, dtype=wp.int32, device=self.device)
        self.lam = wp.zeros(self.count, dtype=float, device=self.device)
        self.ratio = wp.zeros_like(self.lam)
        self.tick = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.start = wp.array([-1], dtype=wp.int32, device=self.device)
        self.enabled = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.nozzles = wp.zeros(2, dtype=wp.vec3, device=self.device)
        self.normals = wp.zeros_like(self.nozzles)
        self.grid = wp.HashGrid(64, 64, 64, device=self.device)
        self.grid.reserve(self.count)
        self.plane_z = .0476000011
        self.graph = None

    def set_source(self, positions, normals, enabled):
        self.nozzles.assign(np.asarray(positions, np.float32))
        self.normals.assign(np.asarray(normals, np.float32))
        self.enabled.assign(np.asarray([int(enabled)], np.int32))

    def step(self):
        wp.launch(_clock, 1, inputs=[self.tick, self.start, self.enabled], device=self.device)
        wp.launch(_predict, self.count,
                  inputs=[self.q, self.velocity, self.predicted, self.active, self.tick, self.start, self.enabled,
                          self.nozzles, self.normals, self.dt, self.volume, self.rate, self.spacing, self.speed, self.emission_count,
                          self.mesh.id, self.plane_z, self.h], device=self.device)
        for _ in range(self.iterations):
            self.grid.build(self.predicted, self.h)
            wp.launch(_density, self.count, inputs=[self.grid.id, self.predicted, self.active, self.lam,
                      self.ratio, self.h, self.volume, self.mesh.id, self.plane_z], device=self.device)
            wp.launch(_correct, self.count, inputs=[self.grid.id, self.predicted, self.active, self.lam,
                      self.correction, self.h, self.volume, self.spacing, self.mesh.id, self.plane_z], device=self.device)
            wp.launch(_apply, self.count, inputs=[self.predicted, self.correction, self.active, self.mesh.id,
                      self.spacing, self.plane_z, self.h], device=self.device)
        wp.launch(_velocity, self.count, inputs=[self.q, self.predicted, self.velocity, self.active, self.dt], device=self.device)
        self.grid.build(self.q, self.h)
        wp.launch(_viscosity, self.count, inputs=[self.grid.id, self.q, self.velocity, self.updated_velocity,
                  self.active, self.h, self.volume, self.viscosity], device=self.device)
        wp.copy(self.velocity, self.updated_velocity)

    def advance_steps(self, count):
        if count < 4 or count % 4:
            raise ValueError('Fluid graph advance requires a positive multiple of four steps')
        # Four fluid steps per graph: small fixed graph, separate from any framework's whole-scene capture.
        if self.graph is None:
            for _ in range(4):
                self.step()
            with wp.ScopedCapture(device=self.device) as capture:
                for _ in range(4):
                    self.step()
            self.graph = capture.graph
            repeats = count // 4 - 1
        else:
            repeats = count // 4
        for _ in range(repeats):
            wp.capture_launch(self.graph)

    def advance_frame(self):
        self.advance_steps(40)
