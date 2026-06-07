import numpy as np
from astropy import units as u
from poliastro.bodies import Earth
from poliastro.twobody import Orbit

# Setup orbits
sat_orbit = Orbit.from_classical(
    Earth,
    a=Earth.R + 500 * u.km,
    ecc=0 * u.one,
    inc=97 * u.deg,
    raan=0 * u.deg,
    argp=0 * u.deg,
    nu=0 * u.deg
)

debris_orbit = Orbit.from_classical(
    Earth,
    a=Earth.R + 495 * u.km,
    ecc=0.0001 * u.one,
    inc=97.5 * u.deg,
    raan=0 * u.deg,
    argp=0.001 * u.deg,
    nu=45 * u.deg
)

# Simulation Parameters
duration = 2 * u.s
fps = 135
dt = (1 / fps) * u.s
steps = int(duration / dt)

print(f"Testing angle calculations over {steps} steps...")

angles_over_time = []

for i in range(min(50, steps)):  # Just check first 50 steps
    t_elapse = i * dt

    # Propagate both objects
    curr_sat = sat_orbit.propagate(t_elapse)
    curr_deb = debris_orbit.propagate(t_elapse)

    # Calculate Relative Vector (Range)
    rel_pos = curr_deb.r - curr_sat.r

    # Simple FOV check: angle between relative vector and satellite velocity
    unit_rel = rel_pos / np.linalg.norm(rel_pos)
    unit_vel = curr_sat.v / np.linalg.norm(curr_sat.v)
    angle_to_target = np.degrees(np.arccos(np.dot(unit_rel, unit_vel)))

    angles_over_time.append({
        'time': t_elapse.value,
        'angle': angle_to_target.value
    })

    if i < 10:  # Print first 10
        print(f"Step {i}: t={t_elapse.value:.3f}s, angle_to_target={angle_to_target.value:.3f}°")

print("\nSummary:")
print(f"Min angle: {min(a['angle'] for a in angles_over_time):.3f}°")
print(f"Max angle: {max(a['angle'] for a in angles_over_time):.3f}°")
print(f"Avg angle: {np.mean([a['angle'] for a in angles_over_time]):.3f}°")

# Check if any would be detected with different FOVs
fov_tests = [5, 10, 15, 20, 30]
for fov in fov_tests:
    detections = sum(1 for a in angles_over_time if a['angle'] < fov/2)
    print(f"FOV {fov}°: {detections}/{len(angles_over_time)} detections")
