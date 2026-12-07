# Open Storehouse

[Download the complete source tree](open-storehouse-source.zip). The archive preserves the original folders for the interface, analysis, Blender MCP bridge and TouchDesigner scripts.

The main Jupyter notebooks, scraping scripts and analysis script can also be read in this repository without unpacking the archive.


Open Storehouse is a local creative coding project for BARC0074. A browser interface organises V&A ceramic and chair records in a virtual storehouse. Visitors can search, retrieve objects, reshape vessel silhouettes, and combine source-linked fragments onto a new clay form.

## Project files

| Stage | Source |
| --- | --- |
| Catalogue collection | `VAM_Ceramics_Scraper.ipynb`, `VAM_Chairs_Scraper.ipynb`, and the two matching Python scripts |
| Image and text analysis | `Dataset_Model_Analysis/Ceramics_and_Chairs_Model_Analysis.ipynb` and `analyse_datasets.py` |
| Warehouse and image interface | `Material_Atlas/storehouse.py`, `storehouse/`, `static_v2/` and the interface notebooks |
| Vessel Lab and workbench | `vessels.py`, `studio.py` and `experience/` inside `Material_Atlas/` |
| Blender export and hand interaction | `mcp_bridge.py`, the scene builders, and `touchdesigner/` inside `Material_Atlas/` |

The coursework sample contains 500 ceramic images and 300 chair images. CLIP ranks images or catalogue descriptions. YOLO supplies object detection results and SAM provides foreground masks for the vessel silhouette study. The three-dimensional forms are design studies based on the source silhouettes and images.

## Run locally

The recorded prototype used Python 3.12 on macOS. Install `requirements.txt` in a virtual environment. Activate that environment before running the launchers. The supplied configuration points to the following companion files relative to the repository root:

- `VAM_Ceramics_Dataset/` and `VAM_Chairs_Dataset/`, with their original metadata CSVs and image folders. Use only authorised copies of the collection material.
- `Dataset_Model_Analysis/ceramics/` and `Dataset_Model_Analysis/chairs/`, plus `run_metadata.json`. These are outputs from the analysis notebook. To regenerate them, use authorised dataset copies and the indicated model checkpoints.
- `workshop2_data/checkpoints/clip-vit-base-patch32/` containing the local [OpenAI CLIP checkpoint](https://huggingface.co/openai/clip-vit-base-patch32) with the PyTorch .bin weight, and `yolo26n.pt` and `sam2.1_b.pt` at the repository root.
- `Material_Atlas/experience/vendor/` with Three.js 0.187.0, MediaPipe Tasks Vision 1.2.3, their WebAssembly runtime and the MediaPipe hand landmark checkpoint `hand_landmarker/float16/1`. Copy this directory from the local project dependencies. The tracked version manifest and licence notices identify the upstream components.
- For the original 3D studies and TouchDesigner demonstration, copy the local `storehouse/models/` and `touchdesigner/assets/` and use the supplied local .toe file. On another computer, update its embedded file paths or build the network from `build_project.py` in a saved TouchDesigner project inside `Material_Atlas/touchdesigner/`.

Open the scraping notebooks from the repository root and the analysis notebook from the root or its containing directory. For the live interface run:

```sh
python Material_Atlas/storehouse.py
```

Open `http://127.0.0.1:8767/experience`. The collection map is at `/` and the Image and Vessel Lab is at `/lab`. For Blender export, run Blender with its MCP add-on and configure the locally installed `blender-mcp` executable and its Python interpreter in `Material_Atlas/config.json`. Browser hand tracking stays local. TouchDesigner can receive the live controls via localhost OSC. The interface also has direct mouse and slider controls.

## Source credits

Original collection records and images are credited to the Victoria and Albert Museum and the rights holders shown on each original record. This public source repository contains code, dependency notes and notebooks with cleared outputs. The raw images, copied catalogue descriptions and image-bearing Blender exports are kept with the local coursework materials. The museum describes reuse conditions in its [website and API terms](https://www.vam.ac.uk/info/va-websites-terms-conditions/).
