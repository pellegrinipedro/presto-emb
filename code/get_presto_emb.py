# =============================================================================
# Presto Embeddings Pipeline: Oct–Jan, Small Argentine AOI from shapefile
#
# Requirements:
#   pip install --no-deps git+https://github.com/nasaharvest/presto.git
#   pip install "numpy>=1.26" "matplotlib>=3.7" torch einops scikit-learn tqdm
#   pip install geopandas pystac-client odc-stac rasterio
#
#   curl -O https://raw.githubusercontent.com/nasaharvest/presto/main/single_file_presto.py
#   curl -O https://raw.githubusercontent.com/nasaharvest/presto/main/data/default_models.pt
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import geopandas as gpd
import torch
import rasterio
from rasterio.transform import from_bounds
from pystac_client import Client
from odc.stac import stac_load
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

from single_file_presto import Presto, BANDS_GROUPS_IDX, NUM_DYNAMIC_WORLD_CLASSES

# =============================================================================
# 0. CONFIG
# =============================================================================

SHP_PATH   = "/Users/pedropellegrini/Documents/projects/github/geofm-exploration/data/test.shp"
START_DATE = "2023-10-01"
END_DATE   = "2024-01-31"
CLOUD_MAX  = 30
RESOLUTION = 10
OUTPUT_TIF = "presto_embeddings.tif"
BATCH_SIZE = 512

# Element84 STAC asset names for Sentinel-2 L2A bands
S2_BANDS       = ["blue", "green", "red", "nir", "rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"]
PRESTO_S2_BANDS = ["B2",  "B3",  "B4",  "B8",  "B5",  "B6",  "B7",  "B8A", "B11", "B12"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# =============================================================================
# 1. LOAD PRESTO MODEL
# =============================================================================

encoder_decoder = Presto.construct()
encoder_decoder.load_state_dict(
    torch.load("default_model.pt", map_location="cpu", weights_only=False)
)
encoder = encoder_decoder.encoder.to(DEVICE).eval()
print("Presto encoder loaded.")


# =============================================================================
# 2. LOAD SHAPEFILE & DERIVE BBOX
# =============================================================================

gdf = gpd.read_file(SHP_PATH)
if gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs(epsg=4326)

bounds   = gdf.total_bounds                 # (minx, miny, maxx, maxy)
bbox     = list(bounds)
centroid = gdf.dissolve().centroid.iloc[0]
lat_c    = centroid.y
lon_c    = centroid.x

print(f"AOI bbox: {bbox}")
print(f"Centroid: lat={lat_c:.4f}, lon={lon_c:.4f}")


# =============================================================================
# 3. DOWNLOAD SENTINEL-2 TIME SERIES
# =============================================================================

catalog = Client.open("https://earth-search.aws.element84.com/v1")

search = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=bbox,
    datetime=f"{START_DATE}/{END_DATE}",
    query={"eo:cloud_cover": {"lt": CLOUD_MAX}},
)

items = list(search.items())
print(f"\nFound {len(items)} Sentinel-2 scenes (cloud cover < {CLOUD_MAX}%)")

if len(items) == 0:
    raise RuntimeError("No scenes found. Try relaxing CLOUD_MAX or widening the date range.")

ds = stac_load(
    items,
    bands=S2_BANDS,
    crs="EPSG:4326",
    resolution=RESOLUTION / 111_000,
    bbox=bbox,
    groupby="solar_day",
    chunks={},
)

print(f"Time steps available: {len(ds.time)}")
print(f"Spatial shape: {ds.dims['latitude']} rows × {ds.dims['longitude']} cols")


# =============================================================================
# 4. BUILD MONTHLY COMPOSITES
# =============================================================================

periods = {
    "oct": ("2023-10-01", "2023-10-31"),
    "nov": ("2023-11-01", "2023-11-30"),
    "dec": ("2023-12-01", "2023-12-31"),
    "jan": ("2024-01-01", "2024-01-31"),
}
months_nums = [9, 10, 11, 0]   # 0-based month integers (Oct=9, Nov=10, Dec=11, Jan=0)

composites = []

for name, (t0, t1) in periods.items():
    subset = ds.sel(time=slice(t0, t1))
    if len(subset.time) == 0:
        print(f"  WARNING: no scenes for {name}, filling with NaN")
        ref = composites[0] if composites else None
        if ref is not None:
            composites.append(np.full_like(ref, np.nan))
        continue
    med = subset.median(dim="time", keep_attrs=True)
    arr = np.stack([med[b].values for b in S2_BANDS], axis=-1)  # (H, W, 10)
    composites.append(arr)
    print(f"  {name}: {len(subset.time)} scenes → composite shape {arr.shape}")

H, W, _ = composites[0].shape
T = len(composites)

stack = np.stack(composites, axis=0)  # (T, H, W, 10)
print(f"\nFull temporal stack shape: {stack.shape}  → (timesteps, H, W, bands)")


# =============================================================================
# 5. HELPER: build Presto input from S2 reflectance
# =============================================================================

# Presto expects 17 bands in this order:
# S1(2), S2_RGB(3), S2_Red_Edge(3), S2_NIR_10m(1), S2_NIR_20m(1), S2_SWIR(2), ERA5(2), SRTM(2), NDVI(1)
# We only have S2 bands, so we'll populate those and mask the rest

def build_presto_input(s2_array_refl, s2_band_names):
    """
    s2_array_refl : (T, num_bands) float32, surface reflectance in [0, 1]
    s2_band_names : list of band name strings (B2, B3, B4, etc.)
    Returns       : x (T, 17), mask (T, 17)  — both as float32 tensors
    """
    T_local = s2_array_refl.shape[0]
    total_bands = sum(len(indices) for indices in BANDS_GROUPS_IDX.values())
    x    = np.zeros((T_local, total_bands), dtype=np.float32)
    mask = np.ones( (T_local, total_bands), dtype=np.float32)  # 1 = masked

    # Map S2 band names to indices in the 17-band array
    # S2_RGB: B2(idx 2), B3(idx 3), B4(idx 4)
    # S2_Red_Edge: B5(idx 5), B6(idx 6), B7(idx 7)
    # S2_NIR_10m: B8(idx 8)
    # S2_NIR_20m: B8A(idx 9)
    # S2_SWIR: B11(idx 10), B12(idx 11)
    band_mapping = {
        "B2": 2, "B3": 3, "B4": 4,      # S2_RGB
        "B5": 5, "B6": 6, "B7": 7,      # S2_Red_Edge
        "B8": 8,                          # S2_NIR_10m
        "B8A": 9,                         # S2_NIR_20m
        "B11": 10, "B12": 11             # S2_SWIR
    }
    
    for i, band in enumerate(s2_band_names):
        if band in band_mapping:
            idx = band_mapping[band]
            x[:, idx]    = s2_array_refl[:, i]
            mask[:, idx] = 0.0  # 0 = observed

    return torch.tensor(x), torch.tensor(mask)


# =============================================================================
# 6. EXTRACT EMBEDDINGS — BATCHED PIXEL INFERENCE
# =============================================================================

lats = ds.latitude.values   # (H,)
lons = ds.longitude.values  # (W,)

embedding_map = np.full((H, W, 128), np.nan, dtype=np.float32)
pixel_coords  = [(i, j) for i in range(H) for j in range(W)]
total_pixels  = H * W
months_tensor = torch.tensor([months_nums], dtype=torch.long)  # (1, T)

print(f"\nRunning Presto inference on {total_pixels} pixels ...")

for batch_start in range(0, total_pixels, BATCH_SIZE):
    batch_pixels = pixel_coords[batch_start : batch_start + BATCH_SIZE]
    B = len(batch_pixels)

    xs_list, masks_list, dw_list, latlons_list = [], [], [], []

    for (i, j) in batch_pixels:
        pixel_ts      = stack[:, i, j, :]                        # (T, 10)
        pixel_ts_refl = pixel_ts.astype(np.float32) / 10_000.0  # → [0, 1]
        missing_t     = np.isnan(pixel_ts_refl).any(axis=-1)     # (T,) bool

        x, mask = build_presto_input(pixel_ts_refl, PRESTO_S2_BANDS)
        mask[missing_t, :] = 1.0  # mask entire missing timesteps

        # Dynamic World not available → fill with ignore value (NUM_DYNAMIC_WORLD_CLASSES)
        dw = torch.full((T,), NUM_DYNAMIC_WORLD_CLASSES, dtype=torch.long)

        xs_list.append(x)
        masks_list.append(mask)
        dw_list.append(dw)
        latlons_list.append(torch.tensor([[lats[i], lons[j]]], dtype=torch.float32))

    x_batch  = torch.stack(xs_list).to(DEVICE)           # (B, T, 18)
    m_batch  = torch.stack(masks_list).to(DEVICE)         # (B, T, 18)
    dw_batch = torch.stack(dw_list).to(DEVICE)            # (B, T)
    ll_batch = torch.cat(latlons_list, dim=0).to(DEVICE)  # (B, 2)
    mo_batch = months_tensor.expand(B, -1).to(DEVICE)     # (B, T)

    with torch.inference_mode():
        # When eval_task=True, encoder returns a single tensor: (B, 128)
        embeddings = encoder(
            x_batch, dw_batch, ll_batch,
            mask=m_batch, month=mo_batch, eval_task=True
        )

    emb_np = embeddings.cpu().numpy()
    for k, (i, j) in enumerate(batch_pixels):
        embedding_map[i, j, :] = emb_np[k]

    if (batch_start // BATCH_SIZE) % 10 == 0:
        done = min(batch_start + BATCH_SIZE, total_pixels)
        print(f"  Processed {done}/{total_pixels} pixels ...")

print("Inference complete.")
print(f"Embedding map shape: {embedding_map.shape}  → (H, W, 128)")


# =============================================================================
# 7. SAVE AS GEOTIFF (128 bands)
# =============================================================================

transform = from_bounds(bbox[0], bbox[1], bbox[2], bbox[3], width=W, height=H)

with rasterio.open(
    OUTPUT_TIF, "w",
    driver="GTiff",
    height=H, width=W,
    count=128,
    dtype=np.float32,
    crs="EPSG:4326",
    transform=transform,
    compress="lzw",
) as dst:
    for b in range(128):
        dst.write(embedding_map[:, :, b], b + 1)

print(f"\nSaved embeddings → {OUTPUT_TIF}")


# =============================================================================
# 8. QUICK VISUAL CHECK — PCA to RGB
# =============================================================================

flat  = embedding_map.reshape(-1, 128)
valid = ~np.isnan(flat).any(axis=1)

pca        = PCA(n_components=3)
pca_result = np.full((H * W, 3), np.nan)
pca_result[valid] = pca.fit_transform(flat[valid])

rgb = pca_result.reshape(H, W, 3)
for c in range(3):
    ch = rgb[:, :, c]
    vmin, vmax = np.nanpercentile(ch, 2), np.nanpercentile(ch, 98)
    rgb[:, :, c] = np.clip((ch - vmin) / (vmax - vmin + 1e-8), 0, 1)

plt.figure(figsize=(8, 8))
plt.imshow(rgb)
plt.title("Presto embeddings — PCA RGB visualisation\n(Oct–Jan, 128→3 dims)")
plt.axis("off")
plt.tight_layout()
plt.savefig("embeddings_pca_preview.png", dpi=150)
plt.show()
print("PCA preview saved → embeddings_pca_preview.png")