# depth-analysis-service: depth input

## Original input (default)
The depth camera's image arrives on the `receive_depth_image` topic as PNG (base64 text, or raw bytes on `<topic>/bytes`),
uint16 in whole mm, 0 = invalid. Heights below 0 mm cannot be represented.

## camera-service-new (`image_options.camera_format: new`)
The service subscribes to the image topic and `<topic>/+`, and handles each message as inference-worker does:

- a payload starting with `{` is a JSON image notice (camera `publish.image_transport: shared_memory`); the pixels are copied from the
  shared-memory slot it names. The reader checks the slot's sequence before and after the copy; an image that was overwritten is skipped
  with a warning.
- otherwise it is a binary frame `[4-byte big-endian header length][JSON header][raw bytes]`, or a piece of a chunk trail
  (`<topic>/<n>` then a closer on `<topic>`), which is joined first.

The image must be mono16. `message_id` is the trigger message's id and is published with the result as before.
`acknowledge: true` (default) makes this service the camera's acknowledging reader; a second service on the same camera must read
with `acknowledge: false`. The reader files are in `app/dependencies/camera_images/` (copied from inference-worker; only the import line of
`chunk_assembler.py` differs).

## Raw counts (`image_options.depth_counts`)
`mm = (count - zero) * mm_per_count`, 0 = no reading (LJ-S640: zero 32768, mm_per_count 0.0102). The image stays uint16: 0 still means
invalid everywhere, so readings at or below 0 mm are kept, the uint16 spike fast path still applies, and only the sampled plate pixels
and the final height computation are converted to mm (spike threshold and plate tolerance stay in mm). Check that
`region_of_interest` lies within the frame (2100 x 2100 for Churchill); a warning is logged when it does not.

## Depth method (`image_options.depth_method`)
`top_pixels` (default): depth is the height reached by `depth_support_px` (50) subject pixels. On glossy plates the LJ-S can read a
small patch well above the surface on some scans (Churchill, 2026-11-20: a ~2 x 6 mm patch 12-25 mm above a green plate, on alternate
scans, inside the slope where other scans had no reading), and 50 such pixels set the depth: 27.8 / 45.7 / 51.4 mm for one unmoved plate.

`sectors`: the subject's valid pixels are split into `sectors` (72) angular sectors round their centroid; each sector's top height is its
`sector_percentile` (99) and the depth is the `across_percentile` (95) of those tops (sectors with fewer than `min_sector_px` readings are
skipped). A reading that covers a few sectors cannot move it; a rim or corners seen all round still set it. Measured on the Churchill frames
and the 47 stored plates: the green plate 22.4 mm on every scan, the false 104.6 / 55.0 mm references 25.2 / 22.6 mm, sparse dark plates
that top_pixels under-read (9.5 / 13.3 mm) 25.6 / 24.5 mm; triangular plates read 2-6 mm lower than top_pixels. About 35 ms per frame more.

