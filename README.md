# Volcanic Hazard Analysis

This project performs statistical analysis on volcanic forcing data from the Holocene and Marine Isotope Stage 3 (MIS3) periods. It generates visualizations and statistical summaries of volcanic return periods using Generalized Extreme Value (GEV) distributions.

## Files

### Scripts

*   **`Vettoretti_2026_Fig1.py`**:
    *   Generates a 4-panel figure (`Figure1.png` and `Figure1.pdf`) illustrating:
        *   (A) Holocene volcanic eruption data (Sigl 2022).
        *   (B) MIS3 volcanic eruption data (Lin 2022) and NGRIP temperature records.
        *   (C) GEV distributions (histograms and fitted curves) for both periods.
        *   (D) Return periods vs. return levels for both periods.
    *   Performs data processing, rebinning, and GEV fitting.

*   **`generate_volcanic_excel.py`**:
    *   Calculates return periods and 95% confidence intervals for specific major volcanic events (e.g., Pinatubo, Tambora, Samalas, Taupo, Mazama).
    *   Uses bootstrapping (1000 iterations) to estimate confidence intervals.
    *   Outputs the results to an Excel file: `Volcanic_Return_Periods.xlsx`.

### Data (in `data/` directory)

The scripts expect the following data files in a `data` subdirectory:
*   `HolVol_volcanic_stratospheric_sulfur_injection_v1.0.nc` (Sigl 2022 Holocene data)
*   `Lin_MIS3_volcanic_supp.xls` (Lin MIS3 data)
*   `Pedro_QSR2018_fig1a.txt` (NGRIP temperature data)

## Dependencies

The following Python libraries are required:

*   `numpy`
*   `pandas`
*   `xarray`
*   `scipy`
*   `matplotlib`
*   `openpyxl` (for writing Excel files)
*   `netCDF4` (for reading .nc files)
*   `xlrd` (optional, may be needed for reading older .xls files)

You can install them via pip:

```bash
pip install numpy pandas xarray scipy matplotlib openpyxl netCDF4 xlrd
```

## Usage

1.  **Generate the Figure:**
    Run the plotting script to create `Figure1.png` and `Figure1.pdf`.

    ```bash
    python Vettoretti_2026_Fig1.py
    ```

2.  **Generate Statistical Summary:**
    Run the analysis script to generate `Volcanic_Return_Periods.xlsx`.

    ```bash
    python generate_volcanic_excel.py
    ```

## Outputs

*   `Figure1.png` / `Figure1.pdf`: Visual summary of the analysis.
*   `Volcanic_Return_Periods.xlsx`: Table containing return levels, calculated return periods (years) for Sigl and Lin datasets, and their corresponding 95% confidence intervals.