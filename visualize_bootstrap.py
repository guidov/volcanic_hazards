import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import genextreme as gev
import matplotlib.pyplot as plt

# --- Configuration ---
OUTPUT_PLOT = "volcanic_bootstrap_histograms.png"
N_BOOT = 1000

# --- Helper Functions ---
def get_return_period_years(level, shape, loc, scale, tscale):
    # CDF: F(x) = exp( - (1 + shape * (x - loc) / scale) ^ (-1/shape) )
    try:
        prob_non_exceedance = gev.cdf(level, shape, loc=loc, scale=scale)
        prob_exceedance = 1 - prob_non_exceedance
    except:
        return np.nan
    
    if prob_exceedance <= 0:
        return np.inf
    rp_bins = 1.0 / prob_exceedance
    rp_years = rp_bins * tscale
    return rp_years

def bootstrap_distributions(data, levels, tscale, n_boot=100):
    """
    Modified to return the raw list of return periods for every bootstrap iteration
    instead of just the confidence intervals.
    """
    boot_results = {l: [] for l in levels}
    n = len(data)
    
    print(f"  - Running {n_boot} iterations...")
    for _ in range(n_boot):
        # Resample with replacement
        resampled_data = np.random.choice(data, size=n, replace=True)
        
        # Fit GEV
        try:
            shape, loc, scale = gev.fit(resampled_data)
        except:
            continue
            
        # Calculate RP for each level
        for lvl in levels:
            rp = get_return_period_years(lvl, shape, loc, scale, tscale)
            # Only append finite, reasonable results for plotting
            if np.isfinite(rp):
                boot_results[lvl].append(rp)
            else:
                # Optional: track infinite results if needed, currently skipped
                pass
                
    return boot_results

# --- Load Data (Identical to original script) ---
print("Loading data...")
try:
    sigl2022 = xr.open_dataset("./data/HolVol_volcanic_stratospheric_sulfur_injection_v1.0.nc", engine='netcdf4')
    lin_volc_data = pd.ExcelFile("./data/Lin_MIS3_volcanic_supp.xls")
    lin_load_data = lin_volc_data.parse('Table S5', header=1)
except Exception as e:
    print(f"Error loading data: {e}")
    print("Please ensure the './data' folder exists with the correct files.")
    exit(1)

# Prepare Lin Data
gicc05_age = lin_load_data[lin_load_data.columns[1]].copy()
volc_load = lin_load_data[lin_load_data.columns[26]].copy()
mis3age = gicc05_age[20:]
mis3_lin_volc_load = volc_load[20:]

# Prepare Sigl Data
sigl2022_years = sigl2022.year.values
contmass = (sigl2022.vssi * 3).values
timevar = np.linspace(-9496+9496, 1892+9496, 11389)
new_contmass = np.full_like(timevar, np.nan)
indices = np.searchsorted(timevar, sigl2022_years + 9496)
new_contmass[indices] = contmass

# --- Rebinning (Identical to original script) ---
print("Rebinning data...")

# Lin
df_lin = pd.DataFrame({'Time': mis3age, 'Load': mis3_lin_volc_load})
num_bins_lin = 23
df_lin['Bin'] = pd.cut(df_lin['Time'], bins=num_bins_lin)
lin_rebinned_df = df_lin.groupby('Bin', observed=False).agg(MaxLoad=('Load', 'max'))
lin_new_df = lin_rebinned_df[2:]
lin_data = lin_new_df["MaxLoad"].values

# Sigl
df_sigl = pd.DataFrame({'Time': timevar, 'Load': new_contmass})
num_bins_sigl = 242
df_sigl['Bin'] = pd.cut(df_sigl['Time'], bins=num_bins_sigl)
sigl_rebinned_df = df_sigl.groupby('Bin', observed=False).agg(MaxLoad=('Load', 'max'))
sigl_new_rebinned_df = sigl_rebinned_df[1:]
sigl_data = sigl_new_rebinned_df["MaxLoad"].values

# Time scales
sigl_tscale = 47.06
lin_tscale = 1520.8

# --- Calculations ---
print("Performing Bootstrap calculations...")

# Define target eruptions
rows_meta = [
    (25, "Pinatubo"),
    (84, "Tambora"),
    (178, "Samalas"),
    (372, "Taupo"),
    (485, "Mazama")
]
target_levels = [r[0] for r in rows_meta]

# Run Bootstraps
print("Processing Sigl Data:")
sigl_dists = bootstrap_distributions(sigl_data, target_levels, sigl_tscale, n_boot=N_BOOT)

print("Processing Lin Data:")
lin_dists = bootstrap_distributions(lin_data, target_levels, lin_tscale, n_boot=N_BOOT)

# --- Plotting ---
print("Generating histograms...")

n_rows = len(rows_meta)
fig, axes = plt.subplots(n_rows, 2, figsize=(14, 4 * n_rows), constrained_layout=True)

# Global Title
fig.suptitle(f"{N_BOOT} Bootstrap Iterations", fontsize=16, fontweight='bold')

for i, (level, name) in enumerate(rows_meta):
    # Plot Sigl (Left Column)
    ax_s = axes[i, 0]
    data_s = sigl_dists[level]
    if len(data_s) > 0:
        ax_s.hist(data_s, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        ax_s.set_xlabel('Return Period (Years)')
        ax_s.set_ylabel('Frequency')
        # Add median line
        median_s = np.median(data_s)
        ax_s.axvline(median_s, color='red', linestyle='dashed', linewidth=1.5, label=f'Median: {int(median_s)}')
        ax_s.legend()
    else:
        ax_s.text(0.5, 0.5, "No finite data", ha='center', transform=ax_s.transAxes)

    title_s = f"Eruption: {name} (Level: {level} Tg SO4)"
    if i == 0:
        title_s = f"Sigl 2022 (Holocene)\n{title_s}"
    ax_s.set_title(title_s)

    # Plot Lin (Right Column)
    ax_l = axes[i, 1]
    data_l = lin_dists[level]
    if len(data_l) > 0:
        ax_l.hist(data_l, bins=50, color='salmon', edgecolor='black', alpha=0.7)
        ax_l.set_xlabel('Return Period (Years)')
        ax_l.set_ylabel('Frequency')
        # Add median line
        median_l = np.median(data_l)
        ax_l.axvline(median_l, color='red', linestyle='dashed', linewidth=1.5, label=f'Median: {int(median_l)}')
        ax_l.legend()
    else:
        ax_l.text(0.5, 0.5, "No finite data", ha='center', transform=ax_l.transAxes)

    title_l = f"Eruption: {name} (Level: {level} Tg SO4)"
    if i == 0:
        title_l = f"Lin 2022 (MIS3)\n{title_l}"
    ax_l.set_title(title_l)

print(f"Saving plot to {OUTPUT_PLOT}...")
plt.savefig(OUTPUT_PLOT, dpi=300)
print("Done.")

