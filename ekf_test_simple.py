import numpy as np

def test_ekf_basic():
    """Test basic EKF functionality without orbital mechanics"""

    print("Testing Basic EKF Implementation")
    print("=" * 40)

    # Simulate measurements with known truth
    np.random.seed(42)  # For reproducible results

    # True angular position (constant for this test)
    true_angle_rad = 0.1  # 0.1 radians

    # Generate simulated measurements
    num_measurements = 20
    measurement_noise_std = np.radians(0.005)  # 0.005 degrees in radians
    process_noise_std = np.radians(0.001)  # Small process noise

    measurements = []
    for i in range(num_measurements):
        # Add measurement noise
        measured_angle = true_angle_rad + np.random.normal(0, measurement_noise_std)
        measurements.append(measured_angle)

    print(f"True angle: {np.degrees(true_angle_rad):.4f}°")
    print(f"Measurement noise: {np.degrees(measurement_noise_std):.4f}°")
    print(f"Number of measurements: {num_measurements}")

    # Initialize EKF
    x_est = np.array([0.0])  # Initial state estimate
    P_est = np.array([[np.radians(1.0)**2]])  # Initial uncertainty: 1 degree

    F = np.array([[1.0]])  # State transition (constant)
    Q = np.array([[process_noise_std**2]])  # Process noise
    H = np.array([[1.0]])  # Measurement matrix

    uncertainties_deg = []

    print("\nEKF Processing:")
    print("-" * 40)

    for i, measurement in enumerate(measurements):
        # Measurement noise for this measurement
        R = np.array([[measurement_noise_std**2]])

        # Prediction step
        x_pred = F @ x_est
        P_pred = F @ P_est @ F.T + Q

        # Measurement
        z = np.array([measurement])

        # Update step
        y = z - H @ x_pred  # Innovation
        S = H @ P_pred @ H.T + R  # Innovation covariance
        K = P_pred @ H.T @ np.linalg.inv(S)  # Kalman gain

        x_est = x_pred + K @ y  # State update
        P_est = (np.eye(1) - K @ H) @ P_pred  # Covariance update

        # Store uncertainty in degrees
        uncertainty_deg = np.degrees(np.sqrt(P_est[0, 0]))
        uncertainties_deg.append(uncertainty_deg)

        if i < 5 or i == num_measurements - 1:
            print("2d")

    # Final results
    final_estimate_deg = np.degrees(x_est[0])
    final_uncertainty_deg = uncertainties_deg[-1]
    initial_uncertainty_deg = np.degrees(np.sqrt(np.radians(1.0)**2))

    # Check if EKF converged to reasonable values
    error_from_truth = abs(final_estimate_deg - np.degrees(true_angle_rad))
    converged = final_uncertainty_deg < initial_uncertainty_deg and error_from_truth < 0.01

    print("\nFinal Results:")
    print(f"True angle: {np.degrees(true_angle_rad):.4f}°")
    print(f"Final estimate: {final_estimate_deg:.4f}°")
    print(f"Final uncertainty: {final_uncertainty_deg:.4f}°")
    print(f"Initial uncertainty: {initial_uncertainty_deg:.2f}°")
    print(f"Error from truth: {error_from_truth:.4f}°")
    print(f"\nEKF {'PASSED' if converged else 'FAILED'} basic functionality test")

    return converged

if __name__ == "__main__":
    test_ekf_basic()
