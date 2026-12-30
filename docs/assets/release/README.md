# Release media of the website (contract)

docs/index.html plays and shows the files below by these exact paths. To replace one, write the new file under the
same name with the same format; the page needs no edit unless the caption in docs/index.html has to change with it
(each media element there carries an `Asset contract` comment). Every file is a Celeris output on the data set its
caption names. Nothing here may come from a data set that is not cleared for publication.

## Movies

| Path | Size | Format | Shown |
| :-- | :-- | :-- | :-- |
| `hero.mp4`, `hero.webm` | 1920 × 1080, 30 fps, no audio, 41.5 s, seamless loop not needed | H.264 High (yuv420p, `+faststart`) and VP9; each under 10 MB | the run section below the hero picture ("Twenty-four movies to a map": β-galactosidase, EMPIAR-10204), plays when scrolled into view |
| `hero_poster.jpg` | 1920 × 1080 | JPEG, under 150 kB | before the movie plays; with reduced motion instead of it. A frame that reads alone (the automatic 2D class selection; the final map is the hero picture) |
| `hero_square.mp4`, `hero_square.webm` | 720 × 720, the same cut as the square master | as above; each under 4 MB | the movie on screens up to 600 px wide |
| `hero_square_poster.jpg` | 720 × 720 | JPEG, under 80 kB | poster of the square movie |
| `reel/<name>.mp4`, `reel/<name>.webm` | 1280 × 720 for map loops, 1920 × 1080 for screen recordings, 30 fps, no audio, 6-10 s, closing on themselves (last frame leads into the first) | H.264 High (yuv420p, `+faststart`) and VP9; each under 4 MB, most under 2 MB (the page never seeks a loop, so one keyframe is enough) | one at a time in the reel |
| `reel/<name>.jpg` | 1280 × 720 | JPEG, under 220 kB; the loop's first frame (`ffmpeg -i reel/<name>.mp4 -frames:v 1 -q:v 3`), so the start does not jump | poster of the loop |
| `launch_<name>.mp4`, `launch_<name>.webm` | 1280 × 720, no audio, 38-49 s (the release movies, scaled from their 1920 × 1080 masters) | H.264 High (yuv420p, `+faststart`) and VP9; each 3-6 MB | `launch_pilus` (helical.html and the reel's Helical tab), `launch_sta_ribosome` (tomography.html, reel Tomography), `launch_lamella_2dtm` (single-particle.html#picking, reel Template matching), `launch_overview` (reel Overview); loaded only when played or selected |
| `launch_<name>.jpg` | 1280 × 720 | JPEG, about 150 kB | poster of the release movie |

Reel names (the tab order on the page): `spa`, `tomography`, `cells`, `helical`, `model_building`,
`dashboard`. `live` and `studio` (both the CB1-Gi map) are not shown, and no picture on the site uses the refined
CB1-Gi map. The loops carry no burned-in caption (labels that are part of the picture, such as the before /
after tags of `model_building`, are allowed and repeated in the caption); their captions are text on the page.
The hero movie carries its own on-screen captions; the page repeats them as text (the facts list and the caption beside
it), so a new cut with other numbers needs those texts updated.

## Hero picture

| Path | Size | Format | Shown |
| :-- | :-- | :-- | :-- |
| `hero_map.webp` | 1040 × 780, transparent ground | WebP, under 150 kB | the picture beside the headline |

The picture is the final map of the hero movie (β-galactosidase, EMPIAR-10204, D2; sharpened,
at a contour enclosing 0.33 × the volume of the PDB 6CVM tetramer), coloured by the four chains of 6CVM fitted to it,
seen down a two-fold axis: the movie's poster render cropped to 4:3, its ground made transparent and scaled to 1040 px.

## Pictures

| Path | Size | Format | Shown |
| :-- | :-- | :-- | :-- |
| `stills/<name>.webp` | 1400 × 1400 (square plates), `cells` 1800 × 1200 | WebP quality about 84, under 250 kB | the Studio figures section, on a white plate; an object on a white or transparent ground reads best |
| `stills/dash_<page>.webp` | 2000 × 1250 (16:10) | WebP quality about 80, under 200 kB | the dashboard pictures |
| `social_card.jpg` | 1200 × 630 | JPEG, under 150 kB | the link preview (`og:image`) |

Still names: `cells` (wide), `spa`, `sta`, `helical` (`membrane`, the CB1-Gi map, is not shown); dashboard pictures: `dash_refine3d`, `dash_live`,
`dash_class2d`. Other files in this folder (banner, tiles except `tile_refine3d` (CB1-Gi, not shown), further dashboard pictures, `media.json` with the captions
and the source of every number) belong to the release material and are not shown on the page. `reel/sta.*` is a spare
loop (the subtomogram average alone); the `tomography` loop shows picks and the average.

The stills `spa`, `sta`, `helical` and `cells` are the lead pictures of the README and docs/assets/fig (specs, job
numbers and render settings in records/figures/renders/lead/NOTES_lead.md): TRPV1 in look A (raster renderer, soft
occlusion, outlines; the hand-flipped local-resolution-filtered map at 2 sigma, coloured by the fitted PDB 3J5P); the
HIV-1 average, the TMV segment (8,944-segment refinement, 2.12 Å) and the lamella in look B (path traced matte,
outlines). Each is the print render (on white) scaled to 92 % of the plate (`cells` 94 %, WebP quality 76 to stay
under 250 kB) and centred on white.

The maps of the `spa`, `sta`, `tomography` and `helical` loops are each refinement's local-resolution-filtered map
(TRPV1 and TMV: the refinement's own; HIV-1: a Sharpen job with local resolution on the same refinement, times the
figure disc about the six-fold axis), smoothed for display by a Gaussian (sigma 0.8 Å; TMV 0.6 Å), with the pieces
smaller than 500 Å³ (TRPV1) or 300 Å³ (HIV-1, TMV) at 0.8 x the contour removed, and drawn at a contour that keeps whole
domains: TRPV1 0.0085 (166,700 Å³ enclosed, one piece), HIV-1 0.026, TMV 0.0033; 1920 × 1080 (96 samples, preset
Dark, temporal denoise), scaled to 1280 × 720. The `helical` loop is the 13,125-segment refinement (2.18 Å).

## Encoding

Settings that meet these limits (ffmpeg with libx264, libvpx-vp9 and libwebp; hero_square.* and the five Studio stills
were made with them):

    H.264:  -c:v libx264 -preset slow -profile:v high -pix_fmt yuv420p -movflags +faststart -an
            hero: -crf 22 -maxrate 3M -bufsize 8M -g 60      square: -crf 23 -maxrate 2M -bufsize 4M -g 60
            loops: -vf scale=1280:-2 (or 1920) -crf 24-25 -maxrate 1.8-2M -bufsize 4M -g 30
    VP9:    -c:v libvpx-vp9 -row-mt 1 -deadline good -cpu-used 2 -pix_fmt yuv420p -an
            hero: -crf 33 -b:v 2.2M -g 60    square: -crf 34 -b:v 1.6M    loops: -crf 35-36 -b:v 1.4-1.6M -g 30
    WebP:   -c:v libwebp -quality 84 -compression_level 6 (dashboard pictures: -quality 80)

One pass in constrained quality: a two-pass VP9 at a fixed rate showed keyframe pulses in the hero.

The hero movies carry the numbers of records/figures/renders/NOTES_bgal2.md and no time. Their captions were redrawn
over the rendered frames (the caption band on its flat ground painted over and the text set again in Atkinson
Hyperlegible Next at the original size, weighted frame by frame by the original's fades). hero.webm was encoded at
-crf 34 -b:v 2.2M and hero_square.webm at -crf 35 -b:v 1.5M (the limits above; at the settings listed, the printable
runs of the compressed data matched a name of the release scan).
