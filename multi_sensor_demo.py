import numpy as np
import matplotlib.pyplot as plt
from astropy import units as u
from poliastro.bodies import Earth
from poliastro.twobody import Orbit

def demonstrate_multi_sensor():
    """Demonstrate the three-sensor configuration"""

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

    # Sensor specs
    fov_deg = 50  # Wide FOV for demonstration
    optical_noise = 0.005

    # Get satellite state
    sat_state = sat_orbit.propagate(0 * u.s)

    # Create a grid of test points around the satellite
    angles = np.linspace(0, 2*np.pi, 36)  # 36 test directions
    ranges = [10, 20, 50]  # km

    # Sensor directions (unit vectors in satellite frame)
    unit_vel = sat_state.v / np.linalg.norm(sat_state.v)  # Forward
    unit_pos = sat_state.r / np.linalg.norm(sat_state.r)  # From Earth to satellite
    unit_nadir = -unit_pos  # Towards Earth
    unit_aft = -unit_vel    # Backward

    print("Multi-Sensor Detection Demonstration")
    print("=" * 50)
    print(f"Satellite altitude: {(sat_orbit.a - Earth.R).to(u.km):.0f}")
    print(f"FOV per sensor: ±{fov_deg/2}°")
    print()

    # Test each range
    for range_km in ranges:
        print(f"Range: {range_km} km")
        print("-" * 30)

        detections_forward = 0
        detections_nadir = 0
        detections_aft = 0

        for angle in angles:
            # Create test point at this angle and range
            # In orbital plane for simplicity
            test_pos = sat_state.r + range_km * 1000 * np.array([
                np.cos(angle),
                np.sin(angle),
                0
            ]) * u.m

            # Create a mock debris orbit at this position
            # (Simplified - just for direction calculation)
            rel_pos = test_pos - sat_state.r
            unit_rel = rel_pos / np.linalg.norm(rel_pos)

            # Check each sensor
            angle_forward = np.degrees(np.arccos(np.dot(unit_rel, unit_vel)))
            angle_nadir = np.degrees(np.arccos(np.dot(unit_rel, unit_nadir)))
            angle_aft = np.degrees(np.arccos(np.dot(unit_rel, unit_aft)))

            if angle_forward.value < fov_deg/2:
                detections_forward += 1
            if angle_nadir.value < fov_deg/2:
                detections_nadir += 1
            if angle_aft.value < fov_deg/2:
                detections_aft += 1

        total_directions = len(angles)
        print(f"  Forward sensor: {detections_forward}/{total_directions} directions ({detections_forward/total_directions*100:.1f}%)")
        print(f"  Nadir sensor:   {detections_nadir}/{total_directions} directions ({detections_nadir/total_directions*100:.1f}%)")
        print(f"  Aft sensor:     {detections_aft}/{total_directions} directions ({detections_aft/total_directions*100:.1f}%)")
        print()

    print("\nSensor Coverage Summary:")
    print("-" * 40)
    print("• Forward Sensor: Detects objects ahead in direction of travel")
    print("• Nadir Sensor: Detects objects towards Earth center (downward)")
    print("• Aft Sensor: Detects objects behind (opposite to velocity)")
    print("• Each sensor has ±25° FOV (50° total cone)")
    print("• Combined coverage provides near-spherical detection capability")

if __name__ == "__main__":
    demonstrate_multi_sensor()
