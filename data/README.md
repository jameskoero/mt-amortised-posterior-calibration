# Field data (not redistributed here)

Peacock, J.R., Siler, D.L., Dean, B.J. & Zielinski, L.A., 2021. Magnetotelluric data from the Gabbs Valley region,
Nevada, 2020. U.S. Geological Survey data release, https://doi.org/10.5066/P9GZ9Z56

Option A (official): download the EDI files from the USGS release above.
Option B (used for the paper): copies distributed in the MIT-licensed repository MTgeophysics/mtpy_data:
    git clone --depth 1 https://github.com/MTgeophysics/mtpy_data
    mkdir -p data/gabbs_valley && cp mtpy_data/mtpy_data/data/grid/gv*.edi data/gabbs_valley/
Scripts read them from data/gabbs_valley/ (or set GV_EDI_DIR).
