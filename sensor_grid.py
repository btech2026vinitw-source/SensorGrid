
"""
CASE STUDY NO. 112
SENSORGRID - SENSOR ARRAY STATISTICS USING NUMPY

This program generates temperature readings for five floors
and performs statistical calculations using NumPy.
"""

import numpy as np
import time


# --------------------------------------------------
# 1. CREATE TEMPERATURE DATA
# --------------------------------------------------

def generate_readings(seed=42):
    """
    Generate a 5x24 array of random temperature readings.

    Parameters:
        seed: Fixed random seed for reproducible results.

    Returns:
        NumPy array containing temperature readings.
    """

    np.random.seed(seed)

    readings = np.random.uniform(18, 35, size=(5, 24))

    return readings


# --------------------------------------------------
# 2. VALIDATE INPUT DATA
# --------------------------------------------------

def validate_readings(readings):
    """
    Check whether the input has the correct shape,
    numeric values and valid temperature range.
    """

    readings = np.asarray(readings)

    if readings.shape != (5, 24):
        raise ValueError("Input must have exactly 5 rows and 24 columns.")

    if not np.issubdtype(readings.dtype, np.number):
        raise ValueError("Temperature readings must be numeric.")

    if not np.all(np.isfinite(readings)):
        raise ValueError("Readings cannot contain NaN or infinity.")

    if np.any((readings < 18) | (readings > 35)):
        raise ValueError("Temperature must be between 18 and 35 Celsius.")

    return readings.astype(float)


# --------------------------------------------------
# 3. CALCULATE STATISTICS
# --------------------------------------------------

def calculate_statistics(readings):

    readings = validate_readings(readings)

    # Mean temperature of each floor.
    # axis=1 calculates across the 24 hourly readings.
    floor_mean = np.mean(readings, axis=1)

    # Average temperature for each hour across all floors.
    hourly_mean = np.mean(readings, axis=0)

    # Find the hottest hour using the highest hourly average.
    hottest_hour = np.argmax(hourly_mean)

    # Standard deviation for each hour across five floors.
    hourly_std = np.std(readings, axis=0)

    # Count all readings above 30 degrees.
    above_30 = readings > 30
    count_above_30 = np.sum(above_30)

    return floor_mean, hottest_hour, hourly_std, count_above_30


# --------------------------------------------------
# 4. REPLACE READINGS ABOVE 34 DEGREES
# --------------------------------------------------

def clean_readings(readings, floor_mean):

    # Create a separate copy to preserve original readings.
    cleaned = readings.copy()

    # Broadcasting converts (5,) into a compatible (5,24) array.
    replacement_values = floor_mean[:, np.newaxis]

    # Boolean mask identifies readings above 34.
    mask = cleaned > 34

    # Replace those readings with their respective floor mean.
    cleaned[mask] = np.broadcast_to(
        replacement_values, cleaned.shape
    )[mask]

    return cleaned


# --------------------------------------------------
# 5. NORMALISE EACH FLOOR
# --------------------------------------------------

def normalise_readings(readings):

    # Minimum and maximum of each floor.
    minimum = np.min(readings, axis=1, keepdims=True)
    maximum = np.max(readings, axis=1, keepdims=True)

    # Avoid division by zero for constant-temperature floors.
    difference = maximum - minimum

    safe_difference = np.where(difference == 0, 1, difference)

    # Min-max normalisation using broadcasting.
    normalised = (readings - minimum) / safe_difference

    return normalised


# --------------------------------------------------
# 6. DISPLAY ARRAY SHAPES AND RESULTS
# --------------------------------------------------

def display_results(readings, floor_mean, hottest_hour,
                    hourly_std, count_above_30,
                    cleaned, normalised):

    print("\n========== SENSORGRID RESULTS ==========")

    print("\nOriginal Temperature Array:")
    print(readings)

    print("\nOriginal Array Shape:", readings.shape)

    print("\nMean Temperature Per Floor:")
    print(floor_mean)

    print("\nHottest Hour:")
    print("Hour:", hottest_hour + 1)
    print("Average Temperature:", np.mean(readings, axis=0)[hottest_hour])

    print("\nStandard Deviation Per Hour:")
    print(hourly_std)

    print("\nNumber of Readings Above 30°C:")
    print(count_above_30)

    print("\nCleaned Temperature Array:")
    print(cleaned)

    print("\nCleaned Array Shape:", cleaned.shape)

    print("\nNormalised Temperature Array:")
    print(normalised)

    print("\nNormalised Array Shape:", normalised.shape)


# --------------------------------------------------
# 7. TESTING WITH THREE INPUT CASES
# --------------------------------------------------

def run_tests():

    print("\n========== TESTING ==========")

    # TEST 1: Typical input
    print("\nTEST 1: Typical Input")

    typical = generate_readings(seed=42)
    print("Shape:", typical.shape)
    print("Valid:", validate_readings(typical).shape == (5, 24))

    # TEST 2: Boundary input
    print("\nTEST 2: Boundary Input")

    boundary = np.full((5, 24), 18.0)
    boundary[0, 0] = 35.0

    result = calculate_statistics(boundary)
    print("Shape:", boundary.shape)
    print("Mean per floor:", result[0])
    print("Readings above 30:", result[3])

    # TEST 3: Invalid input
    print("\nTEST 3: Invalid Input")

    invalid = np.zeros((4, 24))

    try:
        validate_readings(invalid)
    except ValueError as error:
        print("Validation successful:", error)


# --------------------------------------------------
# 8. PERFORMANCE COMPARISON
# --------------------------------------------------

def performance_comparison():

    print("\n========== PERFORMANCE TEST ==========")

    data = np.random.default_rng(42).random(10**6)

    # Loop-based calculation
    start = time.perf_counter()

    total = 0.0

    for value in data:
        total += value

    loop_mean = total / len(data)

    loop_time = time.perf_counter() - start

    # Vectorised calculation
    start = time.perf_counter()

    vector_mean = np.mean(data)

    vector_time = time.perf_counter() - start

    print("Loop Mean:", loop_mean)
    print("Vectorised Mean:", vector_mean)

    print("Loop Execution Time:", loop_time, "seconds")
    print("Vectorised Execution Time:", vector_time, "seconds")

    print("Results Match:", np.isclose(loop_mean, vector_mean))


# --------------------------------------------------
# 9. MAIN PROGRAM
# --------------------------------------------------

def main():

    # Generate data.
    readings = generate_readings()

    # Display important array shapes.
    print("Original Shape:", readings.shape)

    # Calculate statistics.
    floor_mean, hottest_hour, hourly_std, count_above_30 = (
        calculate_statistics(readings)
    )

    # Clean abnormal readings.
    cleaned = clean_readings(readings, floor_mean)

    # Normalise cleaned readings.
    normalised = normalise_readings(cleaned)

    # Display final results.
    display_results(
        readings,
        floor_mean,
        hottest_hour,
        hourly_std,
        count_above_30,
        cleaned,
        normalised
    )

    # Run testing.
    run_tests()

    # Compare performance.
    performance_comparison()


if __name__ == "__main__":
    main()
