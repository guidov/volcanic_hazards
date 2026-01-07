
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import genextreme as gev

# --- Configuration ---
OUTPUT_FILE = "Volcanic_Return_Periods.xlsx"
N_BOOT = 1000

# --- Helper Functions ---
def get_return_period_years(level, shape, loc, scale, tscale):
    # CDF: F(x) = exp( - (1 + shape * (x - loc) / scale) ^ (-1/shape) )
    prob_non_exceedance = gev.cdf(level, shape, loc=loc, scale=scale)
    prob_exceedance = 1 - prob_non_exceedance
    
    if prob_exceedance <= 0:
        return np.inf
    rp_bins = 1.0 / prob_exceedance
    rp_years = rp_bins * tscale
    return rp_years

def bootstrap_return_period(data, levels, tscale, n_boot=100):
    boot_rps = {l: [] for l in levels}
    n = len(data)
    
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
            boot_rps[lvl].append(rp)
            
    # Calculate CI
    results = {}
    for lvl in levels:
        rps = np.array(boot_rps[lvl])
        rps = rps[np.isfinite(rps)]
        if len(rps) > 0:
            lower = np.percentile(rps, 2.5)
            upper = np.percentile(rps, 97.5)
            results[lvl] = (lower, upper)
        else:
            results[lvl] = (np.nan, np.nan)
    return results

def format_ci(ci_tuple):
    if np.isnan(ci_tuple[0]):
        return "NaN"
    return f"({ci_tuple[0]:.1f}, {ci_tuple[1]:.1f})"

# --- Load Data ---
print("Loading data...")
try:
    sigl2022 = xr.open_dataset("./data/HolVol_volcanic_stratospheric_sulfur_injection_v1.0.nc", engine='netcdf4')
    lin_volc_data = pd.ExcelFile("./data/Lin_MIS3_volcanic_supp.xls")
    lin_load_data = lin_volc_data.parse('Table S5', header=1)
except Exception as e:
    print(f"Error loading data: {e}")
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

# --- Rebinning ---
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
print("Performing GEV calculations...")

# Define rows based on user request
# Return level (Tg SO4), S (Tg), Eruption, Source
rows_meta = [
    (25, 8, "Pinatubo", "evolv2k_v4"),
    (84, 28, "Tambora", "evolv2k_v4"),
    (178, 59, "Samalas", "evolv2k_v4"),
    (372, 124, "Taupo", "Mattin, sub."),
    (485, 162, "Mazama", "HolVol1.1")
]

target_levels = [r[0] for r in rows_meta]

# Fit Original
sigl_shape, sigl_loc, sigl_scale = gev.fit(sigl_data)
lin_shape, lin_loc, lin_scale = gev.fit(lin_data)

# Bootstrap
print(f"Bootstrapping {N_BOOT} iterations...")
sigl_cis = bootstrap_return_period(sigl_data, target_levels, sigl_tscale, n_boot=N_BOOT)
lin_cis = bootstrap_return_period(lin_data, target_levels, lin_tscale, n_boot=N_BOOT)

# Build Data
data_output = []
for level, s_tg, eruption, source in rows_meta:
    # Sigl
    s_rp = get_return_period_years(level, sigl_shape, sigl_loc, sigl_scale, sigl_tscale)
    s_ci_str = format_ci(sigl_cis[level])
    
    # Lin
    l_rp = get_return_period_years(level, lin_shape, lin_loc, lin_scale, lin_tscale)
    l_ci_str = format_ci(lin_cis[level])
    
    data_output.append({
        "Return level (Tg SO4)": level,
        "Return period (yrs) Sigl 2022 HolVol": int(round(s_rp)),
        "95%CI_Sigl": s_ci_str,
        "Return period (yrs) Lin 2022": int(round(l_rp)),
        "95%CI_Lin": l_ci_str,
        "S (Tg)": s_tg,
        "Eruption": eruption,
        "Source": source
    })

# Create DataFrame
df = pd.DataFrame(data_output)

# Rename columns to match exact request (using duplicates)
# We can't easily create duplicates in DataFrame construction directly with dicts.
# We will rename columns.
df.columns = [
    "Return level (Tg SO4)",
    "Return period (yrs) Sigl 2022 HolVol",
    "95%CI", # Sigl
    "Return period (yrs) Lin 2022",
    "95%CI", # Lin
    "S (Tg)",
    "Eruption",
    "Source"
]

# --- Save to Excel ---
print(f"Saving to {OUTPUT_FILE}...")
df.to_excel(OUTPUT_FILE, index=False)
print("Done.")
