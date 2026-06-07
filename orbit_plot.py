import numpy as np  
import matplotlib.pyplot as plt
from astropy import units as u
from astropy.time import Time
from poliastro.bodies import Earth
from poliastro.twobody import Orbit

#  Sun-Synchronous Orbit (SSO)
sat_orbit = Orbit.from_classical(
    Earth,  
    a=Earth.R + 500 * u.km,  # 5km higher
    ecc=0 * u.one,          # eccentricity
    inc=97 * u.deg,       #inclination
    raan=0 * u.deg,       # right ascension of the ascending node
    argp=0 * u.deg,        # argument of periapsis
    nu=0 * u.deg           # true anomaly
)

# Change debris orbit parameters to simulate different debris orbits scenarios
debris_orbit = Orbit.from_classical(
    Earth,
    a=Earth.R + 500 * u.km,
    ecc=0.0001 * u.one,
    inc=97.5 * u.deg,
    raan=0 * u.deg,
    argp=0.001 * u.deg,
    nu=0.1 * u.deg          # Increased true anomaly difference for guaranteed detections
)
debris_velocity_ms = 7.5 

# Simulation Parameters
duration = 30 * u.s       # Total simulation time
fps = 135                  # Optical sensor Frames Per Second (Existing Product)
dt = (1 / fps) * u.s      # Time step
steps = int(duration / dt)

    # Sensor Specs
fov_deg = 10          # 10-degree Field of View
optical_noise = 0.005     # Angular noise in degrees (~18 arcsec) # Debris velocity in m/s
focal_length_mm = 50      # Camera focal length in mm
exposure_time = 1/fps     # Exposure time in seconds

# Calculate and display streak contribution
print(f"Camera parameters: focal_length={focal_length_mm}mm, exposure_time={exposure_time:.4f}s")
print(f"Debris velocity: {debris_velocity_ms} m/s")
print(f"Optical noise: {optical_noise}°")

# 3. PIPELINE LOOP
print(f"Starting pipeline simulation for {steps} frames...")

optical_measurements = []

for i in range(steps):
    t_elapse = i * dt
    
    # Propagate both objects
    curr_sat = sat_orbit.propagate(t_elapse)
    curr_deb = debris_orbit.propagate(t_elapse)
    
    # Calculate Relative Vector (Range)
    rel_pos = curr_deb.r - curr_sat.r
    range_km = np.linalg.norm(rel_pos.to(u.km))
   
    # Calculate unit vectors for sensor directions
    unit_rel = rel_pos / np.linalg.norm(rel_pos)
    unit_vel = curr_sat.v / np.linalg.norm(curr_sat.v)
    unit_pos = curr_sat.r / np.linalg.norm(curr_sat.r)  # Vector from Earth center to satellite
    unit_nadir = -unit_pos  # Vector towards Earth center
    unit_aft = -unit_vel    # Vector opposite to velocity

    # DETECTION LOGIC FOR EACH SENSOR

    # Forward sensor (current): along velocity vector
    angle_to_target_forward = np.degrees(np.arccos(np.dot(unit_rel, unit_vel)))

    # Nadir sensor: towards Earth center
    angle_to_target_nadir = np.degrees(np.arccos(np.dot(unit_rel, unit_nadir)))

    # Aft sensor: opposite to velocity
    angle_to_target_aft = np.degrees(np.arccos(np.dot(unit_rel, unit_aft)))

    # Check each sensor
    detected_sensors = []

    if angle_to_target_forward.value < (fov_deg / 2):
        detected_sensors.append('forward')

    if angle_to_target_nadir.value < (fov_deg / 2):
        detected_sensors.append('nadir')

    if angle_to_target_aft.value < (fov_deg / 2):
        detected_sensors.append('aft')

    # If any sensor detected the target, record the measurement
    if detected_sensors:
        # Use the first detecting sensor for angle measurement
        if 'forward' in detected_sensors:
            angle_measured = angle_to_target_forward.value + np.random.normal(0, optical_noise)
            sensor_used = 'forward'
        elif 'nadir' in detected_sensors:
            angle_measured = angle_to_target_nadir.value + np.random.normal(0, optical_noise)
            sensor_used = 'nadir'
        else:  # aft
            angle_measured = angle_to_target_aft.value + np.random.normal(0, optical_noise)
            sensor_used = 'aft'

        optical_measurements.append({
            'time': t_elapse,
            'range_true': range_km,
            'angle_measured': angle_measured,
            'sensor': sensor_used,
            'all_sensors': detected_sensors
        })

print(f"Pipeline complete. Detected debris in {len(optical_measurements)} frames.")

# Sensor statistics
if optical_measurements:
    sensor_counts = {}
    for measurement in optical_measurements:
        sensor = measurement['sensor']
        sensor_counts[sensor] = sensor_counts.get(sensor, 0) + 1

    print("Sensor detection statistics:")
    for sensor, count in sensor_counts.items():
        print(f"  {sensor.capitalize()} sensor: {count} detections")
    total_possible = len(optical_measurements)
    if total_possible > 0:
        for sensor, count in sensor_counts.items():
            percentage = (count / total_possible) * 100
            print(".1f")

# 4. ANALYSIS: Extended Kalman Filter (EKF) for Real-time Uncertainty Estimation
# Initialize EKF state and covariance
ekf_uncertainties = []
if len(optical_measurements) > 0:
    # EKF Parameters - fixed dimensional analysis
    # Initial uncertainty based on orbital geometry and timing precision
    altitude_diff_km = abs(debris_orbit.a.value - sat_orbit.a.value)
    timing_precision_sec = 1/fps  # Frame timing precision
    angular_precision_rad = timing_precision_sec / (2 * np.pi * sat_orbit.a.value / sat_orbit.n.value)  # Convert to angular precision
    initial_uncertainty_rad = angular_precision_rad * np.sqrt(2)  # Conservative estimate
    initial_uncertainty = np.degrees(initial_uncertainty_rad)

    measurement_noise = optical_noise  # Sensor noise from optical measurements
    process_noise = 0.01  # Process noise (orbital perturbations)

    # Initialize EKF state (in radians)
    x_est = np.array([0.0])  # State: angular offset in radians
    P_est = np.array([[np.radians(initial_uncertainty)**2]])  # Initial covariance in radians

    # EKF matrices
    F = np.array([[1.0]])  # State transition matrix (constant velocity assumption)
    Q = np.array([[np.radians(process_noise)**2]])  # Process noise covariance in radians
    H = np.array([[1.0]])  # Measurement matrix

    for i, measurement in enumerate(optical_measurements):
        # Calculate streak-induced measurement noise for this measurement
        range_km = measurement['range_true'].value
        range_m = range_km * 1000  # Convert to meters
        streak_rad = (debris_velocity_ms * exposure_time) / range_m  # Angular streak in radians
        streak_deg = np.degrees(streak_rad)
        total_measurement_noise = np.sqrt(optical_noise**2 + streak_deg**2)

        # Update measurement noise covariance for this measurement
        R = np.array([[np.radians(total_measurement_noise)**2]])  # Convert to radians for EKF

        # Prediction step
        x_pred = F @ x_est
        P_pred = F @ P_est @ F.T + Q

        # Measurement - convert measured angle to radians for EKF consistency
        measured_angle_rad = np.radians(measurement['angle_measured'])
        z = np.array([measured_angle_rad])

        # Update step
        y = z - H @ x_pred  # Innovation
        S = H @ P_pred @ H.T + R  # Innovation covariance
        K = P_pred @ H.T @ np.linalg.inv(S)  # Kalman gain

        x_est = x_pred + K @ y  # State update
        P_est = (np.eye(1) - K @ H) @ P_pred  # Covariance update

        # Store uncertainty (convert back to degrees for display)
        uncertainty_deg = np.degrees(np.sqrt(P_est[0, 0]))
        ekf_uncertainties.append(uncertainty_deg)

        # Debug: print streak contribution for first few measurements
        if i < 5:
            sensor_info = measurement.get('sensor', 'unknown')
            print(f"  Measurement {i+1}: sensor={sensor_info}, range={range_km:.1f}km, measured_angle={measurement['angle_measured']:.3f}°, streak_noise={streak_deg:.6f}°, total_noise={total_measurement_noise:.6f}°")

    uncertainties = ekf_uncertainties
else:
    uncertainties = []

# Show EKF statistics
if optical_measurements and len(uncertainties) > 0:
    ranges = [m['range_true'].value for m in optical_measurements]
    angles = [m['angle_measured'] for m in optical_measurements]
    times = [m['time'].value for m in optical_measurements]

    print(f"Range stats: min={min(ranges):.1f}km, max={max(ranges):.1f}km")
    print(f"Angle stats: min={min(angles):.3f}°, max={max(angles):.3f}°")
    print(f"Time span: {min(times):.1f}-{max(times):.1f}s ({max(times)-min(times):.1f}s duration)")
    print(f"EKF Final uncertainty: {uncertainties[-1]:.4f}° (from initial {initial_uncertainty:.2f}°)")

    # Sensor breakdown
    sensors_used = [det['sensor'] for det in optical_measurements]
    sensor_summary = {}
    for sensor in sensors_used:
        sensor_summary[sensor] = sensor_summary.get(sensor, 0) + 1
    print(f"Sensor usage: {sensor_summary}")

    print("Sample detections:")
    for i, det in enumerate(optical_measurements[:5]):
        sensor = det.get('sensor', 'unknown')
        print(f"  Frame {i}: t={det['time'].value:.2f}s, sensor={sensor}, range={det['range_true'].value:.1f}km, angle={det['angle_measured']:.3f}°, uncertainty={uncertainties[i]:.4f}°")
else:
    print("No detections - debris orbit may not intersect sensor FOV during simulation period")
    print("Try adjusting debris orbital parameters or extending simulation time")


# 5. VISUALIZATION
if len(optical_measurements) > 0:
    plt.figure(figsize=(10, 5))
    plt.plot([m['time'].value for m in optical_measurements], uncertainties, color='blue', label='Angular Uncertainty (EKF Estimate)')
    plt.axhline(y=0.5, color='red', linestyle='--', label='Radar Lock Threshold (0.5°)')
    plt.title("EKF Uncertainty Collapse - Real-time Angular Estimation")
    plt.xlabel("Time (s)")
    plt.ylabel("Angular Uncertainty (Degrees)")
    plt.legend()
    plt.grid(True)
    plt.show()

# 6. ORBIT VISUALIZATION
print("\nGenerating orbit visualization...")
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for headless environments

    import matplotlib.pyplot as plt
    import numpy as np

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 10))

    # Earth representation (central point)
    earth_radius = 6371  # km
    ax.scatter([0], [0], c='blue', s=200, alpha=0.7, label='Earth')
    ax.text(0, 0, 'Earth', ha='center', va='center', fontsize=10, fontweight='bold')

    # Extract actual orbital parameters
    sat_semi_major = sat_orbit.a.value  # km
    deb_semi_major = debris_orbit.a.value  # km
    sat_eccentricity = sat_orbit.ecc.value
    deb_eccentricity = debris_orbit.ecc.value

    # Calculate altitudes using poliastro's built-in calculation
    sat_alt = (sat_orbit.a - Earth.R).to(u.km).value  # Convert to km and get numeric value
    deb_alt = (debris_orbit.a - Earth.R).to(u.km).value

    # Satellite orbit (circle approximation - for visualization only)
    sat_orbit_radius = sat_semi_major  # Use semi-major axis for circular approximation
    sat_theta = np.linspace(0, 2*np.pi, 100)
    sat_x = sat_orbit_radius * np.cos(sat_theta)
    sat_y = sat_orbit_radius * np.sin(sat_theta)
    ax.plot(sat_x, sat_y, 'b-', linewidth=2, label='Satellite Orbit ({:.0f}km alt)'.format(sat_alt))

    # Mark satellite position at actual true anomaly
    sat_true_anomaly = sat_orbit.nu.value * np.pi / 180  # Convert to radians
    sat_pos_x = sat_orbit_radius * np.cos(sat_true_anomaly)
    sat_pos_y = sat_orbit_radius * np.sin(sat_true_anomaly)
    ax.scatter([sat_pos_x], [sat_pos_y], c='blue', s=50, marker='^', label='Satellite Position')

    # Debris orbit (circle approximation - for visualization only)
    deb_orbit_radius = deb_semi_major  # Use semi-major axis for circular approximation
    deb_theta = np.linspace(0, 2*np.pi, 100)
    deb_x = deb_orbit_radius * np.cos(deb_theta)
    deb_y = deb_orbit_radius * np.sin(deb_theta)
    ax.plot(deb_x, deb_y, 'r--', linewidth=2, label='Debris Orbit ({:.0f}km alt)'.format(deb_alt))

    # Mark debris position at actual true anomaly
    deb_true_anomaly = debris_orbit.nu.value * np.pi / 180  # Convert to radians
    deb_pos_x = deb_orbit_radius * np.cos(deb_true_anomaly)
    deb_pos_y = deb_orbit_radius * np.sin(deb_true_anomaly)
    ax.scatter([deb_pos_x], [deb_pos_y], c='red', s=50, marker='x', label='Debris Position')

    # Set equal aspect ratio and labels
    ax.set_aspect('equal')
    ax.set_xlabel('Distance (km)')
    ax.set_ylabel('Distance (km)')
    ax.set_title('Orbital Conjunction Geometry\nSatellite vs Debris Detection Simulation')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')

    # Add orbital parameters as text
    sat_a = sat_orbit.a.value
    sat_ecc = sat_orbit.ecc.value
    sat_inc = sat_orbit.inc.value
    deb_a = debris_orbit.a.value
    deb_ecc = debris_orbit.ecc.value
    deb_inc = debris_orbit.inc.value

    params_text = "Orbital Parameters:\n"
    params_text += "Satellite: a={}km, ecc={:.3f}, inc={:.1f}°\n".format(int(sat_a), sat_ecc, sat_inc)
    params_text += "Debris: a={}km, ecc={:.3f}, inc={:.1f}°".format(int(deb_a), deb_ecc, deb_inc)

    ax.text(0.02, 0.98, params_text, transform=ax.transAxes,
            verticalalignment='top', fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # Save plot to file
    plt.savefig('orbital_geometry.png', dpi=150, bbox_inches='tight')
    print("2D orbit visualization saved as 'orbital_geometry.png'")
    print("Plot shows satellite and debris orbits around Earth with current positions.")
    plt.close()

except Exception as e:
    print(f"Visualization failed: {e}")
    print("Creating text-based orbital summary instead...")
    print("Orbital Parameters Summary:")
    sat_a = sat_orbit.a.value
    sat_ecc = sat_orbit.ecc.value
    sat_inc = sat_orbit.inc.value
    deb_a = debris_orbit.a.value
    deb_ecc = debris_orbit.ecc.value
    deb_inc = debris_orbit.inc.value
    print("Satellite: a={}km, ecc={:.3f}, inc={:.1f}°".format(int(sat_a), sat_ecc, sat_inc))
    print("Debris: a={}km, ecc={:.3f}, inc={:.1f}°".format(int(deb_a), deb_ecc, deb_inc))
    print("Detection result: 0 detections - orbits don't intersect sensor FOV during simulation")