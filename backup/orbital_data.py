
from datetime import datetime, timezone, timedelta
from sgp4.api import Satrec, jday
import pandas as pd

# STEP 1: READ ALL TLE RECORDS

with open("tle_data.txt", "r") as file:
    lines = [line.strip() for line in file if line.strip()]

records = []

for i in range(0, len(lines), 3):
    name = lines[i]
    line1 = lines[i + 1]
    line2 = lines[i + 2]

    satellite = Satrec.twoline2rv(line1, line2)

    # STEP 2: CHECK TLE FRESHNESS

    epoch_year = int(line1[18:20])
    epoch_day = float(line1[20:32])

    if epoch_year >= 57:
        full_year = 1900 + epoch_year
    else:
        full_year = 2000 + epoch_year

    tle_epoch = datetime(
        full_year, 1, 1, tzinfo=timezone.utc
    ) + timedelta(days=epoch_day - 1)

    current_time = datetime.now(timezone.utc)
    tle_age_days = (
        current_time - tle_epoch
    ).total_seconds() / 86400

    print("\nSatellite:", name)
    print("TLE Age:", round(tle_age_days, 2), "days")

    if tle_age_days < 0:
        print("WARNING: TLE epoch is in the future!")
    elif tle_age_days > 7:
        print("WARNING: TLE DATA IS OUTDATED!")
    else:
        print("TLE DATA IS WITHIN THE 7-DAY THRESHOLD.")

    records.append((name, satellite))

# STEP 3: GENERATE ORBITAL PREDICTIONS

start_time = datetime.now(timezone.utc)
orbital_data = []

for name, satellite in records:

    for minute in range(31):

        prediction_time = start_time + timedelta(minutes=minute)

        jd, fr = jday(
            prediction_time.year,
            prediction_time.month,
            prediction_time.day,
            prediction_time.hour,
            prediction_time.minute,
            prediction_time.second +
            prediction_time.microsecond / 1_000_000
        )

        error, position, velocity = satellite.sgp4(jd, fr)

        if error != 0:
            print("SGP4 error for", name, ":", error)
            continue

        orbital_data.append({
            "Timestamp_UTC": prediction_time.isoformat(),
            "Satellite": name,
            "X_km": position[0],
            "Y_km": position[1],
            "Z_km": position[2],
            "VX_km_s": velocity[0],
            "VY_km_s": velocity[1],
            "VZ_km_s": velocity[2],
            "Coordinate_Frame": "TEME"
        })

# STEP 4: SAVE CSV

df = pd.DataFrame(orbital_data)

df.to_csv("orbital_output.csv", index=False)

print("\nORBITAL DATA GENERATION COMPLETE!")
print("Total successful records:", len(df))
print("Number of satellites:", df["Satellite"].nunique())
print("File saved as orbital_output.csv")

print("\nFirst 5 records:")
print(df.head())
