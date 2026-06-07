import numpy as np

# Camera and debris parameters
debris_velocity_ms = 7.5  # m/s
focal_length_mm = 50      # mm
focal_length_m = focal_length_mm / 1000  # Convert to meters
fps = 135
exposure_time = 1/fps     # seconds
optical_noise_deg = 0.005 # degrees

print("Streak Noise Calculation Demo")
print("=" * 40)
print(f"Debris velocity: {debris_velocity_ms} m/s")
print(f"Camera focal length: {focal_length_mm} mm")
print(f"Frame rate: {fps} fps")
print(f"Exposure time: {exposure_time:.4f} s")
print(f"Optical noise: {optical_noise_deg}°")
print()

# Test different ranges
ranges_km = [5, 10, 20, 50, 100]  # km

print("Streak contribution at different ranges:")
print("Range (km) | Streak (°) | Total noise (°)")
print("-" * 40)

for range_km in ranges_km:
    range_m = range_km * 1000  # Convert to meters

    # Streak angular uncertainty in radians
    # θ_streak = (velocity × exposure_time) / range
    streak_rad = (debris_velocity_ms * exposure_time) / range_m

    # Convert to degrees
    streak_deg = np.degrees(streak_rad)

    # Total measurement noise (optical + streak)
    total_noise_deg = np.sqrt(optical_noise_deg**2 + streak_deg**2)

    print(f"{range_km:8.0f}     | {streak_deg:8.4f}   | {total_noise_deg:8.4f}")

print()
print("Key observations:")
print(f"- At close range ({ranges_km[0]}km), streak dominates: {np.degrees((debris_velocity_ms * exposure_time) / (ranges_km[0] * 1000)):.4f}°")
print(f"- At far range ({ranges_km[-1]}km), streak is negligible: {np.degrees((debris_velocity_ms * exposure_time) / (ranges_km[-1] * 1000)):.6f}°")
print("- Optical noise (0.005°) becomes significant at longer ranges")

# Calculate streak length in focal plane for visualization
print()
print("Streak length in focal plane:")
streak_length_mm = debris_velocity_ms * exposure_time * 1000  # mm (since focal length is in mm)
print(f"Physical streak length: {streak_length_mm:.4f} mm")
print("This represents the smearing length during exposure")
print("At 50mm focal length, angular streak = physical_streak / focal_length")
print(f"For 5km range: θ = {np.degrees(streak_length_mm/1000 / 5):.4f}°")
