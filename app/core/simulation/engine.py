import numpy as np
import datetime
import random

class Die:
    def __init__(self, x, y, defect=False):
        self.x = x
        self.y = y
        self.defect = defect

class WaferMap:
    def __init__(self, diameter_mm=300, die_size_mm=12, die_spacing_mm=1, edge_exclusion_mm=3):
        self.diameter_mm = diameter_mm
        self.die_size_mm = die_size_mm
        self.die_spacing_mm = die_spacing_mm
        self.edge_exclusion_mm = edge_exclusion_mm
        self.dies = self._generate_die_coordinates()

    def _generate_die_coordinates(self):
        """
        Generates die coordinates based on die size, spacing, and edge exclusion,
        as defined in SPEC.md.
        """
        radius = self.diameter_mm / 2
        effective_radius = radius - self.edge_exclusion_mm
        step = self.die_size_mm + self.die_spacing_mm

        # Estimate grid dimension and center it
        grid_dim = int(np.ceil(self.diameter_mm / step))
        start = -step * (grid_dim // 2) + step / 2

        dies = []
        for i in range(grid_dim):
            for j in range(grid_dim):
                x, y = start + i * step, start + j * step
                # Check if the die center is within the effective wafer radius
                if x**2 + y**2 <= effective_radius**2:
                    dies.append(Die(x, y))
        return dies

    def set_defects(self, defect_mask, additive=True):
        for die, defect in zip(self.dies, defect_mask):
            if additive:
                die.defect = die.defect or defect
            else:
                die.defect = defect

    def get_defect_map_as_binary_array(self):
        return np.array([1 if die.defect else 0 for die in self.dies])

class DefectGenerator:
    def __init__(self):
        self.patterns = {
            'ring': self.generate_ring_defect,
            'small_ring': self.generate_small_ring_defect,
            'quarter_arc': self.generate_quarter_arc_defect,
            'solid_circle': self.generate_solid_circle_defect,
            'radial_scratch': self.generate_radial_scratch_defect,
            'right_swirl': self.generate_right_swirl_defect, # Archimedean Spiral
            'random': self.generate_random_defect
        }

    def generate_ring_defect(self, wafermap):
        rng = np.random.default_rng()
        center_x, center_y = rng.normal(0, 5), rng.normal(0, 5)
        inner_radius = rng.uniform(60, 75)
        outer_radius = rng.uniform(80, 90)

        die_coords = np.array([[d.x, d.y] for d in wafermap.dies])
        r = np.sqrt((die_coords[:, 0] - center_x)**2 + (die_coords[:, 1] - center_y)**2)
        defects = (r >= inner_radius) & (r <= outer_radius)
        return defects.tolist()

    def generate_small_ring_defect(self, wafermap):
        rng = np.random.default_rng()
        center_x, center_y = rng.normal(0, 5), rng.normal(0, 5)
        inner_radius = rng.uniform(10, 15)
        outer_radius = rng.uniform(15, 20)

        die_coords = np.array([[d.x, d.y] for d in wafermap.dies])
        r = np.sqrt((die_coords[:, 0] - center_x)**2 + (die_coords[:, 1] - center_y)**2)
        defects = (r >= inner_radius) & (r <= outer_radius)
        return defects.tolist()

    def generate_quarter_arc_defect(self, wafermap):
        rng = np.random.default_rng()
        quadrant = rng.choice(['q2', 'q4'])
        if quadrant == 'q2':
            q_start, q_end = np.pi/2, np.pi
        else: # q4
            q_start, q_end = 3*np.pi/2, 2*np.pi

        radius = rng.uniform(100, 140)
        width = rng.uniform(5, 10)
        inner_radius, outer_radius = radius - width / 2, radius + width / 2
        center_x, center_y = rng.normal(0, 10), rng.normal(0, 10)

        die_coords = np.array([[d.x, d.y] for d in wafermap.dies])
        x, y = die_coords[:, 0] - center_x, die_coords[:, 1] - center_y
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta[theta < 0] += 2 * np.pi  # Adjust to [0, 2pi]

        in_quadrant = (theta >= q_start) & (theta <= q_end)
        in_radius = (r >= inner_radius) & (r <= outer_radius)
        defects = in_quadrant & in_radius
        return defects.tolist()

    def generate_solid_circle_defect(self, wafermap):
        rng = np.random.default_rng()
        # Random center within the wafer
        max_r_offset = wafermap.diameter_mm / 2 * 0.8
        r_offset = rng.uniform(0, max_r_offset)
        theta_offset = rng.uniform(0, 2 * np.pi)
        center_x = r_offset * np.cos(theta_offset)
        center_y = r_offset * np.sin(theta_offset)
        radius = rng.uniform(10, 60)

        die_coords = np.array([[d.x, d.y] for d in wafermap.dies])
        r = np.sqrt((die_coords[:, 0] - center_x)**2 + (die_coords[:, 1] - center_y)**2)
        defects = r <= radius
        return defects.tolist()

    def generate_radial_scratch_defect(self, wafermap):
        """Generates 1 to 3 linear scratches originating near the center."""
        rng = np.random.default_rng()
        num_scratches = rng.integers(1, 4)
        die_coords = np.array([[d.x, d.y] for d in wafermap.dies])
        defects = np.zeros(len(wafermap.dies), dtype=bool)

        for _ in range(num_scratches):
            angle = rng.uniform(0, 2 * np.pi)
            length = rng.uniform(80, 150)
            width_dies = rng.integers(1, 4)

            # Scratch line vector
            u_x, u_y = np.cos(angle), np.sin(angle)
            die_step = wafermap.die_size_mm + wafermap.die_spacing_mm
            width_mm = width_dies * die_step / 2

            # Vector from origin to each die
            v_x, v_y = die_coords[:, 0], die_coords[:, 1]

            # Project die vectors onto the scratch line
            proj_len = v_x * u_x + v_y * u_y
            
            # Perpendicular distance from die center to scratch line
            dist_perp = np.abs(v_x * u_y - v_y * u_x)

            on_scratch = (proj_len > 0) & (proj_len < length) & (dist_perp < width_mm)
            defects |= on_scratch

        return defects.tolist()

    def generate_random_defect(self, wafermap):
        rng = np.random.default_rng()
        probability = rng.uniform(0.001, 0.01)
        return rng.random(len(wafermap.dies)) < probability

    def generate_right_swirl_defect(self, wafermap):
        # True right-hand (clockwise) Archimedean spiral: r = a + b*theta
        rng = np.random.default_rng()
        swirl_a = rng.uniform(0, 15)   # Start distance from center
        swirl_b = rng.uniform(20, 40)  # Distance between arms
        swirl_width = rng.uniform(10, 20)
        swirl_start = rng.uniform(0, 2*np.pi)
        swirl_turns = rng.uniform(2, 3)  # more turns for a clear spiral
        swirl_end = swirl_start + swirl_turns * 2 * np.pi
        center_x, center_y = rng.normal(0, 10), rng.normal(0, 10)

        die_coords = np.array([[d.x, d.y] for d in wafermap.dies])
        x, y = die_coords[:, 0] - center_x, die_coords[:, 1] - center_y
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta[theta < 0] += 2 * np.pi

        # Unwrap theta for multiple turns
        theta_unwrapped = theta.copy()
        for i in range(1, int(swirl_turns) + 2):
            mask = r > (swirl_a + swirl_b * (swirl_start + (i - 0.5) * 2 * np.pi))
            theta_unwrapped[mask] += i * 2 * np.pi

        spiral_r = swirl_a + swirl_b * (theta_unwrapped - swirl_start)
        in_spiral = (
            (theta_unwrapped >= swirl_start) &
            (theta_unwrapped <= swirl_end) &
            (np.abs(r - spiral_r) < swirl_width)
        )
        return in_spiral.tolist()

    def apply_pattern(self, wafermap, pattern_name, additive=True, **kwargs):
        if pattern_name in self.patterns:
            defect_mask = self.patterns[pattern_name](wafermap, **kwargs)
            wafermap.set_defects(defect_mask, additive=additive)
        else:
            raise ValueError(f"Unknown pattern: {pattern_name}")

class Wafer:
    def __init__(self, name):
        self.name = name
        self.wafermap = WaferMap()
        # Generate a random timestamp within the last 30 days
        now = datetime.datetime.now()
        random_seconds = random.uniform(0, 30 * 24 * 3600)
        self.timestamp = now - datetime.timedelta(seconds=random_seconds)
        self.defect_count = 0
        self.cluster_label = -1
        self.classification_label = "N/A"
        self.classification_confidence = 0.0

    def count_defects(self):
        self.defect_count = sum(die.defect for die in self.wafermap.dies)
        return self.defect_count

def generate_wafers(num_wafers=20):
    wafers = []
    defect_gen = DefectGenerator()
    pattern_names = list(defect_gen.patterns.keys())
    for i in range(num_wafers):
        wafer = Wafer(name=f"W{i+1:03d}")
        num_patterns = random.randint(1, 2)
        chosen_patterns = random.sample(pattern_names, k=num_patterns)
        for pattern in chosen_patterns:
            defect_gen.apply_pattern(wafer.wafermap, pattern, additive=True)
        wafer.count_defects()
        wafers.append(wafer)
    return wafers