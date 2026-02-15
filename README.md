# Presto Embeddings Extraction

This project provides a pipeline to extract Presto embeddings from Sentinel-2 satellite imagery over a custom area of interest (AOI) defined by a shapefile. It generates spatially-explicit 128-dimensional embedding vectors that can be used for downstream geospatial machine learning tasks.

## Overview

The pipeline:
1. Loads a shapefile to define the area of interest
2. Downloads Sentinel-2 L2A imagery from Element84 STAC catalog
3. Creates monthly median composites for specified time periods
4. Runs the Presto encoder model on each pixel's time series
5. Outputs a 128-band GeoTIFF with Presto embeddings
6. Generates a PCA RGB visualization for quick validation

## What is Presto?

[Presto](https://github.com/nasaharvest/presto) is a pretrained geospatial foundation model developed by NASA Harvest. It generates embeddings from satellite time series data that capture rich spatiotemporal patterns useful for crop mapping, land cover classification, and other Earth observation tasks.

## Requirements

### Dependencies

Install the required packages:

```bash
pip install --no-deps git+https://github.com/nasaharvest/presto.git
pip install -r dependencies.txt
```

### Model Weights

Download the pretrained Presto model:

```bash
curl -O https://raw.githubusercontent.com/nasaharvest/presto/main/data/default_model.pt
```

Place the `default_model.pt` file in the `code/` directory.

### Single File Presto Module

The `single_file_presto.py` module is included in this repository. It contains a standalone implementation of the Presto model architecture.

## Usage

### 1. Prepare Your Shapefile

Place your shapefile in the `data/` directory. The shapefile should define your area of interest. The example uses `test.shp`, but you can modify this in the configuration section of `get_presto_emb.py`.

### 2. Configure Parameters

Edit the configuration section in `get_presto_emb.py`:

```python
SHP_PATH   = "path/to/your/shapefile.shp"
START_DATE = "2023-10-01"
END_DATE   = "2024-01-31"
CLOUD_MAX  = 30              # Maximum cloud cover percentage
RESOLUTION = 10              # Spatial resolution in meters
OUTPUT_TIF = "presto_embeddings.tif"
BATCH_SIZE = 512             # Adjust based on available GPU memory
```

### 3. Run the Pipeline

```bash
cd code
python get_presto_emb.py
```

The script will:
- Load the shapefile and compute the bounding box
- Search for Sentinel-2 scenes in the specified date range
- Download and process the imagery
- Extract embeddings for each pixel
- Save results to `presto_embeddings.tif`
- Generate `embeddings_pca_preview.png` for visualization

## Outputs

### 1. `presto_embeddings.tif`
A GeoTIFF file with 128 bands, where each band represents one dimension of the Presto embedding. Each pixel contains a 128-dimensional feature vector encoding the temporal and spectral characteristics of that location.

### 2. `embeddings_pca_preview.png`
A PCA-reduced RGB visualization of the embeddings for quick quality assessment.

## Technical Details

### Input Data Processing

The pipeline processes Sentinel-2 bands:
- Blue (B2), Green (B3), Red (B4)
- NIR (B8), Red Edge (B5, B6, B7), NIR narrow (B8A)
- SWIR (B11, B12)

Monthly median composites are computed to reduce noise and cloud contamination.

### Presto Input Format

Presto expects 17-band input including:
- Sentinel-1 (2 bands) - filled with zeros/masked
- Sentinel-2 (10 bands) - populated from downloaded data
- ERA5 climate data (2 bands) - filled with zeros/masked
- SRTM elevation (2 bands) - filled with zeros/masked
- NDVI (1 band) - filled with zeros/masked
- Dynamic World land cover (categorical) - set to ignore value

Only Sentinel-2 bands are populated; missing data sources are masked.

### Batch Processing

The script processes pixels in batches to efficiently utilize GPU/CPU resources. Batch size can be adjusted based on available memory.

## Project Structure

```
.
├── README.md
├── dependencies.txt           # Python dependencies
├── code/
│   ├── get_presto_emb.py     # Main pipeline script
│   ├── single_file_presto.py # Presto model architecture
│   └── default_model.pt      # Pretrained weights (download separately)
└── data/
    └── test.shp              # Example shapefile (+ associated files)
```

## Hardware Requirements

- **GPU**: Recommended for faster inference (CUDA-compatible)
- **RAM**: 16GB+ recommended for larger AOIs
- **Disk**: Space for downloaded Sentinel-2 imagery and output GeoTIFF

## Troubleshooting

**No scenes found**: Try increasing `CLOUD_MAX` or expanding the date range.

**Out of memory**: Reduce `BATCH_SIZE` or process a smaller AOI.

**Missing bands/data**: Ensure Sentinel-2 coverage exists for your AOI and time period.

## Citation

If you use Presto in your research, please cite:

```
@article{tseng2023presto,
  title={Presto: A foundation model for the Earth system},
  author={Tseng, Gabriel and others},
  journal={arXiv preprint arXiv:2304.14065},
  year={2023}
}
```

## License

This project uses the Presto model from NASA Harvest. Please refer to the [original Presto repository](https://github.com/nasaharvest/presto) for licensing information.

## Acknowledgments

- NASA Harvest for developing and open-sourcing Presto
- Element84 for providing the Sentinel-2 STAC catalog
- ESA for Sentinel-2 data
