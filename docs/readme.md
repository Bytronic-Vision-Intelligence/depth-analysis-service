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

## Depth profile (`image_options.depth_profile`)
Absent or `false` (default): no profile, the output is unchanged. `true` or `{ring_mm: 2.0, min_ring_px: 30}`: the output also
carries `depth_profile`, the subject's median height above the plate in rings `ring_mm` wide round the subject's centroid, from the
centre outwards, as JSON text (for example `"[22.41, 22.38, null, ...]"`, mm to 3 decimals; `null` for a ring with fewer than
`min_ring_px` readings). It is text so database-service can store it in a TEXT column and compare it (database-service
`profile_match`). Two parts of near-equal height and outline can differ in the shape of their well and rim; at Churchill
(trial of 2026-12-02) WH VPOB and APR AB6 differ by about 1.15 mm RMS in profile while repeat scans of one part, moved, differ
by 0.12-0.25 mm. Costs a few ms per frame.

This adds a key to the output message: consumers that do not know it ignore it. References need a profile to be compared,
so a site that turns it on must also add profiles to its stored references (recapture, or compute them from stored depth images).

## Edge check (`image_options.edge_check`)
Absent or `false` (default): no check, the output is unchanged. `true` or `{margin_px: 5}`: the output also carries
`outline_at_edge` (true when the subject's outline comes closer than `margin_px` to a side of the cropped image),
`edge_sides` (the sides it is that close to, of `left`, `top`, `right`, `bottom`) and `edge_margin_px` (its smallest distance
to a side, px). A plate that runs past the region is cut off there: its perimeter and radius read short and it is searched as a
smaller plate. In the Churchill 800-item run (7-8 Dec 2026) a cut outline was the first cause of 146 of 236 misses (failure
analysis of 2026-12-09, story CH-DEP-01). The check only reports; database-service `refuse_cut_outline` decides what to do.
With the default 5, an outline 4 px from a side is flagged and one 5 px away is not; `margin_px` 0 flags nothing.


## Output
`{depth, perimeter, radius, depth_method, message_id}` on `send_depth_analysis`, plus `depth_profile` and the edge-check keys when they are turned on. `depth_method` names how `depth` was taken
(`top_pixels` or `sectors`). Stored with each reference (a `depth_method` column in database-service) and searched with
`{exact: true}`, it stops a search from comparing a depth with a reference measured the other way. Consumers that do not know
the key ignore it.
