# Live processing during single-particle data collection

## In plain words

Live can pick particles from one micrograph while the microscope records the next movie. Each stage starts from
the work its input has finished so far. The first map can therefore be ready while movies are still arriving.

The two routes differ in how they find particle orientations. *Classical* groups similar views and builds a
starting map from the selected classes. *Template poses* uses a known structure to estimate an orientation for
each match. It can show a map sooner, but the search itself favours features in the template.

## From a movie to a particle

1. Import waits for a movie's file size to settle. [[motionctf]] aligns its frames and fits the contrast transfer
   function (CTF). The Motion & CTF card shows the latest corrected micrograph and its fit.
2. The *Micrograph gate* decides which micrographs the picker receives. By default it follows the limits and
   manual choices on the motion correction job's micrograph panel (see [[curate]]).
3. The picker records results for each micrograph as it finishes. For [[pick]], [[deeppick]] and [[templatematch]],
   the Pick card shows the latest searched micrograph with picks, the number of micrographs searched, total picks,
   picks per micrograph and the threshold. A picker waiting for new micrographs has caught up with its input.
4. [[extract]] cuts out the particles as picks become available. A micrograph with no kept picks counts as searched
   and contributes no particles to a round. Without a saved box (`box_px`), the particles are kept at the
   micrographs' pixel size when a 3D refinement of them fits the session's smallest GPU with 2× padding; otherwise
   they are Fourier-cropped to the largest box that fits, and the job's log says so. The same rule applies to the
   refinement's re-extraction and to Extract nodes. A saved box sets the pixel size yourself. While movies are
   still being processed, the session's other jobs share the GPU with the continuous refinement; a refinement round
   then works at a smaller box (Fourier-cropped as it loads) so that it still runs with 2× padding in the memory that is
   free, but never at a Nyquist coarser than 0.8 times the resolution of the map it starts from. A round that finds
   no other job on its GPU uses the whole card.

### Sharing a GPU

With automatic sharing and a known card size, Live allows two workers on a 16 GB GPU to keep at least 6 GB
available per worker. Movie stages normally keep their slots between passes. If both slots are occupied, the next stage
waits until one is free. Its card shows the reason. Stop a stage to free a slot, or raise *Live → Jobs per GPU*
if memory permits. Running workers keep the limit they started with, so you may need to stop and restart them.
Sharing among more workers leaves less memory for each.

Between rounds, continuous Class2D and Refine3D can release their GPU for each other or for a movie stage
in the same session. They can also free host memory for a movie stage recovering from a memory shortage.
Live resumes the same job when work is due.

*GPU yielding* is experimental and off by default. It extends these releases to other jobs and allows idle
movie stages to release their GPU between passes.

Jobs queued outside Live wait for their Live input to finish, even with Follow or streaming enabled.
Use the Live stages to pick, extract or classify during collection. A follower already running keeps its
slot through a temporary GPU release and checks for the last micrographs when its input finishes.
If the input stops or fails, the running follower ends and frees its slot. A queued job waits while Live
decides whether to retry or waits for disk space. Once the stage stops or gives up, a new Pick, Extract
or Denoise job can use the retained output as a fixed input, even with Follow selected.

## From particles to a map

On *Classical*, the default route, the particle filter runs before [[class2d]]. After class selection, [[initialmodel]]
estimates a starting map and poses for [[refine3d]]. Choosing TemplateMatch as the picker alone leaves these stages
in place.

On *Template poses*, TemplateMatch supplies the positions for extraction and the default poses for the extracted
particles. [[reconstruct]] combines their images at those poses. This skips the particle filter, 2D classification,
class selection and ab initio modelling. The micrograph gate still applies before picking. Continuous refinement
starts with the map and poses of the best reconstruction.

### When another reconstruction starts

The particle count and the time interval are alternative triggers. For example, suppose a round used 3,000
extracted particles, `step` is 1,000 and `every_s` is 300. Another round can start at 4,000 particles. If only
3,200 are available when the five minutes have elapsed, it can use those 3,200. With no additional particles it
waits. These counts describe the input. A score limit can reduce how many images contribute to the map.

At the end of collection, the remaining particles can trigger a final reconstruction below the usual threshold.
If the disk fills up, refinement waits while reconstruction can retry. An idle refinement can release memory
for reconstruction and resume from its best round. If the final reconstruction fails permanently, refinement
finishes with its best completed round. The failed reconstruction remains visible on its own card.

### The end of the collection

Some steps happen once, at the end of the collection: 2D classification runs a last round on every particle, the
selection of that round is final, ab initio starts on it even below its usual particle count, and the refinement runs
its last round on the whole box. *Collection finished* in the page header marks that end. Once no new movie has
arrived for one minute after it was pressed, those steps start. A pause without new movies only marks the session
as paused (after 10 minutes by default), and nothing is made final. A dewar fill or a grid exchange therefore does not
start ab initio on the small selection of that moment. If nobody presses the button, the collection counts as over
after 60 minutes without a new movie. A movie that arrives later takes the end back, and the session goes on.

## In the code

The session counts completed micrographs and sums the kept picks or extracted particles from the job's catalog
rows. A round can start before the input job writes its final summary.

{{code celeris.livesession._so_far}}

## Settings

| Setting | What it changes |
|---|---|
| *Pick* on *Template poses* | Choose a map job (`template`) or a map file (`template_file`). Set the point group (`sym`) and particle diameter in Å (`diameter_a`). The default `mode` is *fast*. |
| *Reconstruct* timing | `step` counts additional extracted particles. `every_s` is the interval in seconds for a smaller increase. |
| *Reconstruct* scores | `min_fit` requires a matching score $z$ at least this high. Zero adds no score cut. This leaves the picker's threshold unchanged. |
| *Reconstruct* defocus and symmetry | `pose_defocus` uses each pick's fitted defocus when enabled. The map inherits the picker's `sym` unless you specify a different symmetry. |
| *Paused after (s)* | No new movie for this long marks the session as paused. Nothing is made final. |
| *Over without Finished after (s)* | No new movie for this long, without *Collection finished*, ends the collection. |
| *Webhook* | An http or https address to which each new notification (a choice waited for, the session's end, a failure) is sent once as JSON. None by default: the dashboard banner and browser notifications need no outside service. |
| *Relax to 15, 20 Å if too few pass* | When fewer classes than ab initio needs pass the resolution rule's limit (10 Å by default), that round's limit is relaxed to 15 Å, then 20 Å. The event and the Select job record the limit that passed (`live_rule_res_a`). On by default. |
| *GPU yielding* | This experimental option lets idle Live stages release their slots between passes. It is off by default. |
| *Jobs per GPU* | Live calculates a share from the available GPUs and memory. A value chosen on the Live page overrides that calculation. An individual job's explicit value takes precedence. |

## Reading the results

Check the preview alongside the counts. A high pick count concentrated at an ice edge has a different cause from
the same count spread across the sample. Open the Pick card to inspect the full micrograph and adjust the threshold.
The [single-particle guide](../guide-spa.md#live-mode) explains when to repeat extraction.

**Template bias** arises because the same template guides the selection and orientation of particles in both
halves of the data. A feature in the template can therefore appear in both half maps. The warning on the card
allows processing to continue. To test the feature, leave it out of the template with `omit_sphere`, repeat the
search and inspect the omitted region in the reconstruction. See [[templatematch]] for the limits of this test.
