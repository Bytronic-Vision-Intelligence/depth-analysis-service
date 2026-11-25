**Bytronic microservice Template**

Purpose: A minimal Python worker template to jumpstart microservice projects.

**Prerequisites**:
- Python 3.8 or newer
- pip

**Quick Start**:
1. Clone the repository.
2. Create and activate a virtual environment (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Edit configuration at `app/dependencies/config.yaml` as needed.
4. Run tests:

```powershell
python -m pytest test
```

**Configuration**:
- Main config: `app/dependencies/config.yaml`.
- Use the loader in `app/dependencies/loadConfig.py` to read settings from code.

**Project layout**:
- `app/` — application code and dependencies
- `docs/` — documentation and license
- `test/` — tests and examples
- `tools/` — helper scripts

**Notes**:
- See `app/readme.md` for app-specific instructions.
- License: see `docs/LISENCE`.


**Depth input** (`image_options` in the service config):
- Default: images from the original camera-service (PNG/base64 or raw-bytes strips, uint16 mm, 0 = invalid).
- `camera_format: new`: images from camera-service-new, read from shared memory (JSON image notice) or from MQTT binary frames / chunk trails, as the camera is configured. `acknowledge: true` (default) makes this service the camera's acknowledging reader; use `false` for any additional reader. It must be an unquoted `true`/`false`: anything else stops the service at start-up. An image overwritten before or while it is copied is skipped with a warning.
- `depth_counts: {zero: 32768, mm_per_count: 0.0102}`: the image is raw height counts (0 = no reading) instead of mm. Heights of 0 mm or below stay valid. Absent = values are mm. A camera that sends its own `depth_counts` in the image message (camera-service-new's Keyence driver does) overrides this per image, with a warning if the two differ, so with such a camera this setting is not needed.
- `depth_method: sectors` (or `{type: sectors, sectors: 72, sector_percentile: 99, across_percentile: 95, min_sector_px: 50}`): depth is the `across_percentile` of the angular sectors' top heights instead of the height reached by 50 pixels, so a reflection read above a glossy plate in a few sectors cannot set it. Absent = `top_pixels`, as before. References must be captured with the method that searches them.
- Details: `docs/readme.md`.

**Output** (`send_depth_analysis`): `{depth, perimeter, radius, depth_method, message_id}`. `depth_method` (`top_pixels` or `sectors`) is new: store it with each reference and search it with database-service `search_tolerances: {depth_method: {exact: true}}`, so a search never compares depths measured two different ways.
