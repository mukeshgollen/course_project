"""2D obstacle world and enemy motion policies for drone tracking experiments."""
from dataclasses import dataclass
import heapq
import numpy as np

POLICIES = ('periodic', 'zigzag', 'random_walk', 'waypoints')


@dataclass
class TrackingConfig:
    # Durations/rates must give integer numbers of simulation steps.
    dt: float = 0.1
    duration: float = 80.0
    gps_hz: float = 1.0
    vision_hz: float = 1.0
    gps_sigma: float = 0.2
    imu_sigma: float = 0.01
    vision_sigma: float = 0.1
    initial_bias_sigma: float = 1e-6
    bias_walk: float = 1e-6
    acceleration_walk: float = 0.03
    ugv_speed: float = 1.0
    ugv_radius: float = 0.3
    random_turn_seconds: float = 1.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        self.steps(self.duration)
        self.steps(self.random_turn_seconds)
        self.every(self.gps_hz)
        self.every(self.vision_hz)

    def steps(self, seconds):
        count = seconds / self.dt
        if count < 1 or not np.isclose(count, round(count)):
            raise ValueError('Durations and measurement periods must be multiples of dt')
        return int(round(count))

    def every(self, hz):
        return self.steps(1.0 / hz)


class ObstacleWorld:
    """Sphere footprints in a fixed 24 x 24 m world; ground motion only.

    Drone altitude and obstacle occlusion are outside the planar model.
    Collision checks inflate circles by the UGV radius and test entire segments.
    """
    size = 24.0
    start = np.array([2.0, 2.0])

    def __init__(self, ugv_radius=0.3):
        self.radius = ugv_radius
        self.obstacles = np.array([
            [5., 5., 0.8], [11., 4., 1.2], [18., 5., 1.5],
            [7., 10., 1.4], [14., 10., 0.7], [20., 12., 1.0],
            [4., 16., 1.1], [11., 17., 1.6], [17., 19., 0.9],
        ])
        self.resolution = 0.5
        self.n = int(self.size / self.resolution) + 1
        self.free = np.array([[self.segment_free(self.point((i, j)), self.point((i, j)))
                               for j in range(self.n)] for i in range(self.n)])
        self.free_nodes = np.argwhere(self.free)

    def point(self, node):
        return np.asarray(node, dtype=float) * self.resolution

    def segment_free(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        if np.any(np.minimum(a, b) < self.radius) or np.any(np.maximum(a, b) > self.size-self.radius):
            return False
        delta = b-a
        fraction = np.clip(((self.obstacles[:, :2]-a) @ delta) /
                           max(float(delta @ delta), 1e-15), 0, 1)
        closest = a + fraction[:, None]*delta
        distance = np.linalg.norm(closest-self.obstacles[:, :2], axis=1)
        return bool(np.all(distance > self.obstacles[:, 2]+self.radius+1e-6))

    def random_goal(self, rng):
        return self.point(self.free_nodes[rng.integers(len(self.free_nodes))])

    def _anchor(self, p):
        distances = np.linalg.norm(self.free_nodes*self.resolution-p, axis=1)
        for idx in np.argsort(distances):
            node = tuple(self.free_nodes[idx])
            if self.segment_free(p, self.point(node)):
                return node
        raise ValueError('Point has no accessible grid anchor')

    def route(self, start, goal):
        """A* with swept collision checks, then line-of-sight path shortening."""
        if not self.segment_free(start, start) or not self.segment_free(goal, goal):
            raise ValueError('Route endpoints must be free')
        if self.segment_free(start, goal):
            return [np.asarray(goal).copy()]
        first, last = self._anchor(start), self._anchor(goal)
        queue, cost, parent = [(0., first)], {first: 0.}, {}
        moves = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        closed = set()
        while queue:
            _, node = heapq.heappop(queue)
            if node in closed:
                continue
            if node == last:
                break
            closed.add(node)
            for di, dj in moves:
                nxt = (node[0]+di, node[1]+dj)
                if not (0 <= nxt[0] < self.n and 0 <= nxt[1] < self.n) or not self.free[nxt]:
                    continue
                if not self.segment_free(self.point(node), self.point(nxt)):
                    continue
                distance = cost[node]+np.hypot(di, dj)*self.resolution
                if distance < cost.get(nxt, np.inf):
                    cost[nxt], parent[nxt] = distance, node
                    heuristic = np.linalg.norm(self.point(nxt)-self.point(last))
                    heapq.heappush(queue, (distance+heuristic, nxt))
        if last not in cost:
            raise RuntimeError('No collision-free route found')
        nodes = [last]
        while nodes[-1] != first:
            nodes.append(parent[nodes[-1]])
        raw = [np.asarray(start)] + [self.point(n) for n in reversed(nodes)] + [np.asarray(goal)]
        result, i = [], 0
        while i < len(raw)-1:
            j = len(raw)-1
            while not self.segment_free(raw[i], raw[j]):
                j -= 1
            result.append(raw[j].copy())
            i = j
        return result


class EnemyMotion:
    """Kinematic ground policies with exact swept collision checks.

    No heading state. Velocity/acceleration are finite differences of sampled
    position/velocity; sharp waypoint turns are intentionally possible.
    """
    def __init__(self, world, cfg, policy, seed=7):
        if policy not in POLICIES:
            raise ValueError(f'Unknown policy {policy}')
        self.world, self.cfg, self.policy = world, cfg, policy
        self.rng = np.random.default_rng(seed)
        self.state = np.r_[world.start.copy(), np.zeros(4)]
        self.route_points, self.goal_index, self.tick = [], 0, 0
        self.direction = np.array([1., 0.])
        if policy == 'periodic':
            # Smooth wavy loop around the scattered obstacles. Sample by arc
            # length for nearly constant speed rather than angular speed.
            theta = np.linspace(np.pi, 3*np.pi, 8193)
            c, s = np.cos(theta), np.sin(theta)
            radius = 10.5/(c**6+s**6)**(1/6) + 0.45*np.sin(4*theta)
            self.periodic_points = 12 + radius[:, None]*np.column_stack([c, s])
            self.periodic_points[-1] = self.periodic_points[0]
            self.periodic_distance = np.r_[0., np.cumsum(np.linalg.norm(
                np.diff(self.periodic_points, axis=0), axis=1))]
            self.periodic_steps = int(np.ceil(self.periodic_distance[-1]/(cfg.ugv_speed*cfg.dt)))
            self.state[:2] = self.periodic_points[0]
            self.goals = []
        elif policy == 'zigzag':
            forward = [np.array((22 if i % 2 == 0 else 2, y), float)
                       for i, y in enumerate([2, 6, 10, 14, 18, 22])]
            self.goals = forward + forward[-2::-1] + [world.start.copy()]
        else:
            self.goals = []

    def step(self):
        p, old_v = self.state[:2].copy(), self.state[2:4].copy()
        distance = self.cfg.ugv_speed*self.cfg.dt
        if self.policy == 'periodic':
            arc = ((self.tick+1) % self.periodic_steps) / self.periodic_steps * self.periodic_distance[-1]
            new_p = np.array([np.interp(arc, self.periodic_distance, self.periodic_points[:, j])
                              for j in range(2)])
        elif self.policy == 'random_walk':
            refresh = self.tick % self.cfg.steps(self.cfg.random_turn_seconds) == 0
            if refresh or not self.world.segment_free(p, p+distance*self.direction):
                # Independent uniform directions at each refresh; reject steps
                # through obstacles or boundaries rather than clipping positions.
                for _ in range(256):
                    angle = self.rng.uniform(-np.pi, np.pi)
                    direction = np.array([np.cos(angle), np.sin(angle)])
                    if self.world.segment_free(p, p+distance*direction):
                        self.direction = direction
                        break
                else:
                    self.direction = np.zeros(2)
            new_p = p+distance*self.direction
        else:
            while not self.route_points:
                if self.policy == 'waypoints':
                    goal = self.world.random_goal(self.rng)
                    if np.linalg.norm(goal-p) < 3:
                        continue
                else:
                    goal = self.goals[self.goal_index % len(self.goals)]
                    self.goal_index += 1
                self.route_points = self.world.route(p, goal)
            target = self.route_points[0]
            delta = target-p
            length = np.linalg.norm(delta)
            new_p = p+delta*min(1., distance/max(length, 1e-12))
            if length <= distance+1e-10:
                self.route_points.pop(0)
        if not self.world.segment_free(p, new_p):
            raise RuntimeError('Motion policy generated a collision')
        v = (new_p-p)/self.cfg.dt
        self.state = np.r_[new_p, v, (v-old_v)/self.cfg.dt]
        self.tick += 1
        return self.state.copy()
