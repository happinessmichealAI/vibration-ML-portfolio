"""
download_data.py
CWRU bearing data is not bundled in this repo (large files, redistribution
not offered by the source). Download it yourself first:

  1. Go to https://engineering.case.edu/bearingdatacenter/download-data-file
  2. Download these files into a local folder (e.g. ./cwru_extract/):

     normal_baseline/  Normal_0.mat, Normal_1.mat, Normal_2.mat, Normal_3.mat
     12k_drive_end/    IR007_0.mat ... IR028_3.mat   (inner race, all severities/loads)
                       OR007at6_0.mat ... OR021at6_3.mat  (outer race, 6 o'clock position)
                       B007_0.mat ... B028_3.mat      (ball fault, all severities/loads)

  3. Keep the folder structure above -- src/load_cwru.py expects it.

This script just checks the expected files are present and reports what's
missing, since we can't fetch them for you (site requires manual navigation).
"""

import os

EXPECTED = {
    "normal_baseline": [f"Normal_{i}.mat" for i in range(4)],
    "12k_drive_end": (
        [f"IR{sz}_{ld}.mat" for sz in ["007","014","021","028"] for ld in range(4)] +
        [f"OR{sz}at6_{ld}.mat" for sz in ["007","014","021"] for ld in range(4)] +
        [f"B{sz}_{ld}.mat" for sz in ["007","014","021","028"] for ld in range(4)]
    ),
}

def check(data_root="cwru_extract"):
    missing = []
    for folder, files in EXPECTED.items():
        for fname in files:
            path = os.path.join(data_root, folder, fname)
            if not os.path.exists(path):
                missing.append(path)
    if not missing:
        print(f"All {sum(len(v) for v in EXPECTED.values())} expected files found in {data_root}/")
    else:
        print(f"Missing {len(missing)} files. Download them from the CWRU Bearing Data Center:")
        print("https://engineering.case.edu/bearingdatacenter/download-data-file\n")
        for m in missing[:10]:
            print(f"  - {m}")
        if len(missing) > 10:
            print(f"  ... and {len(missing)-10} more")

if __name__ == "__main__":
    check()
