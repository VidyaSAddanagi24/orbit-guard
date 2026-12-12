import urllib.request
from urllib.parse import urlencode
from pathlib import Path

# Project files
PROJECT_FOLDER = Path(__file__).parent
TLE_FILE = PROJECT_FOLDER / "tle_data.txt"

def get_norad_id(line1):
    return line1[2:7].strip()

def download_tle(norad_id):
    url = "https://celestrak.org/NORAD/elements/gp.php?" + urlencode({
        "CATNR": norad_id,
        "FORMAT": "TLE"
    })

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ORBITGUARD/1.0"}
    )

    with urllib.request.urlopen(request, timeout=20) as response:
        lines = response.read().decode("utf-8").strip().splitlines()

    lines = [line.strip() for line in lines if line.strip()]

    if len(lines) < 2:
        raise ValueError(f"No valid TLE received for NORAD ID {norad_id}")

    line1, line2 = lines[-2], lines[-1]

    if not line1.startswith("1 ") or not line2.startswith("2 "):
        raise ValueError(f"Invalid TLE format for NORAD ID {norad_id}")

    if get_norad_id(line1) != norad_id:
        raise ValueError(f"NORAD ID mismatch for {norad_id}")

    return line1, line2


def main():
    if not TLE_FILE.exists():
        print("ERROR: tle_data.txt not found.")
        return

    original_lines = [
        line.strip()
        for line in TLE_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if len(original_lines) % 3 != 0:
        print("ERROR: Existing TLE file does not contain complete 3-line records.")
        return

    updated_records = []

    print("ORBITGUARD - AUTOMATIC TLE UPDATE")
    print("----------------------------------")

    try:
        for i in range(0, len(original_lines), 3):
            satellite_name = original_lines[i]
            old_line1 = original_lines[i + 1]
            norad_id = get_norad_id(old_line1)

            print(f"\nDownloading: {satellite_name}")
            print(f"NORAD ID: {norad_id}")

            new_line1, new_line2 = download_tle(norad_id)

            updated_records.extend([
                satellite_name,
                new_line1,
                new_line2
            ])

            print("TLE successfully updated.")

    except Exception as error:
        print("\nUPDATE FAILED:", error)
        print("Original tle_data.txt has not been changed.")
        return

    temporary_file = TLE_FILE.with_suffix(".tmp")
    temporary_file.write_text(
        "\n".join(updated_records) + "\n",
        encoding="utf-8"
    )
    temporary_file.replace(TLE_FILE)

    print("\n----------------------------------")
    print("ALL SATELLITE TLE DATA UPDATED!")
    print("Updated satellites:", len(updated_records) // 3)
    print("Saved to:", TLE_FILE)


if __name__ == "__main__":
    main()
