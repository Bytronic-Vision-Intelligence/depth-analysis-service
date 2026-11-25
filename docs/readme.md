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

## Raw counts (`image_options.depth_counts`, or `depth_counts` in the image message)
A camera that sends raw counts can put its own scale in each image message (`depth_counts: {zero, mm_per_count}`, camera-service-new
response.schema.json). That scale is used for that image; the configured one is the fallback for cameras that do not send it, and a
warning is logged when both are present and differ. An image whose scale is malformed is skipped with a warning.

`mm = (count - zero) * mm_per_count`, 0 = no reading (LJ-S640: zero 32768, mm_per_count 0.0102). The image stays uint16: 0 still means
invalid everywhere, so readings at or below 0 mm are kept, the uint16 spike fast path still applies, and only the sampled plate pixels
and the final height computation are converted to mm (spike threshold and plate tolerance stay in mm). With `camera_format: new`
the service checks that `region_of_interest` lies within each frame and logs a warning when it does not (the frame size is set in the
camera's config, so a change there would otherwise silently crop less). All three keys are checked at start-up: `depth_counts` must
have exactly `zero` and `mm_per_count` as numbers, `acknowledge` must be an unquoted `true` or `false`.

## Depth method (`image_options.depth_method`)
`top_pixels` (default): depth is the height reached by `depth_support_px` (50) subject pixels. On glossy subjects a laser profiler
can read a small patch well above the surface on some scans (typically inside a slope where other scans have no reading), and 50 such
pixels are enough to set the depth, so one unmoved subject can measure differently from scan to scan.

`sectors`: the subject's valid pixels are split into `sectors` (72) angular sectors round their centroid; each sector's top height is its
`sector_percentile` (99) and the depth is the `across_percentile` (95) of those tops (sectors with fewer than `min_sector_px` readings are
skipped). A reading that covers a few sectors cannot move it; a rim or corners seen all round still set it. The sectors use the closed
subject mask, not its convex hull, so floor pixels inside the hull's concave parts do not pull the tops down on sparse dark subjects.
Shapes whose top is reached in only a few directions (triangles, for example) read a few mm lower than with `top_pixels`. It costs
roughly 35 ms per frame more.

References must be captured with the same `depth_method` that searches them: switching method changes stored depths, so a site that
switches must recapture its references.


## Output
`{depth, perimeter, radius, depth_method, message_id}` on `send_depth_analysis`. `depth_method` names how `depth` was taken
(`top_pixels` or `sectors`). Stored with each reference (a `depth_method` column in database-service) and searched with
`{exact: true}`, it stops a search from comparing a depth with a reference measured the other way. Consumers that do not know
the key ignore it.
