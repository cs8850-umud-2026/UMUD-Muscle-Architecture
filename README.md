# UMUD-Muscle-Architecture

**CS 8850: Automatic Muscle Architecture Estimation from Ultrasound Images**
This project uses a PyTorch U-Net to segment muscle fascicles in ultrasound images for the UMUD Muscle Architecture project. It exports binary masks at the original image dimensions for downstream measurements.

Ultrasound image → fascicle/aponeurosis segmentation → geometry → pennation angle, fascicle length and muscle thickness.


| What you need | Where to go |
|---|---|
| Your next task and current status | [Team Kanban](https://github.com/orgs/cs8850-umud-2026/projects/2) |
| Scope, inputs, deliverables and acceptance checks | [Task issues](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues) — open the card assigned to you |
| How to keep GitHub up to date | [GitHub working agreement](#github-working-agreement) below |
| Original project rationale and responsibility discussion | [Discussion #1](https://github.com/orgs/cs8850-umud-2026/discussions/1) |
| Delivered OpenCV baseline | [Member 2 module](member2_opencv/) · [merged PR #2](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/pull/2) |
| Bonus requirements and evidence | [Course bonus evidence](#course-bonus-evidence) below |


**Before starting work:** read your issue, check dependencies, agree the next deliverable and update the board. Keep one task record: Projects displays the same issues; do not create a second tracker with competing statuses.
The selected model uses uncropped grayscale images resized to 512 × 512 and nearest-neighbor resizing for training masks. It was trained with `0.5 × BCEWithLogitsLoss + soft Dice loss`. The selected checkpoint is from **epoch 25**.



### What every member updates
Both checkpoints were evaluated on the same 239 original-size validation masks. Dice and IoU are averaged across images. Foreground precision and recall pool pixel counts across images. Each model's threshold was selected by mean Dice on this validation set.

1. **Before work:** use an existing issue or create a clearly scoped one. Record one coordination lead, contributors, inputs/dependencies, deliverables, acceptance checks and an agreed target date. Add it to the existing Project. Do not invent course deadlines.
2. **When work starts:** move the card to **In Progress**. Use a task branch for code/model changes; identify the branch in the issue.
3. **After meaningful progress:** add a short update with what changed, an evidence link, the next action and any blocker. Update at least once per week while actively assigned, and before team meetings. This is our team convention, not an additional instructor rule.
4. **When ready for review:** link the PR, reproduction instructions, configuration and results; move the card to **Review**. A commit pushed to a branch is not the same as an accepted delivery.
5. **After acceptance:** the reviewer records what was checked, links the accepted commit/PR or final artifact, and moves the card to **Done**. Keep issues and the board consistent.


Progress update format:
The half-BCE checkpoint was selected for its slightly higher validation Dice (+0.0008). Foreground recall was 0.24 percentage points lower. These results are from the validation set used for model and threshold selection.

> Completed: …  
> Evidence (PR/commit/results): …  
> Next step: …  
> Blocked by / help needed: …  
> Target date or revised estimate: …
## Other experiments

| Status | Meaning | Required evidence |
|---|---|---|
| Todo | Scoped but not started | Lead, next deliverable and dependencies |
| In Progress | Someone is actively working | Work update and current branch/artifact |
| Review | Delivery ready; validation or merge pending | PR/artifact, run instructions and results |
| Done | Agreed scope accepted and handed off | Acceptance note and final links |


**Blocked work:** keep its real progress state and state the blocker, dependency and person needed in the issue; do not move it to Done. When a dependency becomes ready, record the next action.
1. Open `UMUD_UNet_Complete.ipynb` and enable a GPU runtime.
2. Mount Google Drive. Set `DATA_ROOT` to the extracted dataset and `MANIFEST` to the team's split CSV.
3. Install `imagecodecs` alongside `tifffile` to read LZW-compressed TIFFs.
4. Run the data audit and review the image–mask alignment overlays.
5. Set `SIZE = 512`, use the uncropped `FascicleDataset`, and set `RUN_TRAINING = False` to load the selected checkpoint.
6. Point `EXISTING_CHECKPOINT` to the path below and set the export threshold to **0.45**.

**Existing closed issues:** #3–#7 were already marked completed before the 2026-10-24 cleanup. Their historical status is retained. Their new evidence checklists do not certify acceptance and unchecked boxes do not prove missing work. Owners should link existing evidence and reopen only if substantive work remains. Future completion follows the criteria above.


### Delivery and review rules
Selected checkpoint, relative to the `unet_runs` directory:

- Link the issue in the PR. Use a descriptive title and state the behavior changed, how it was checked, and limitations. Use an automatic closing reference only when the PR actually completes the issue's scope; otherwise use a normal related-issue link.
- Include reproducible commands, dependency/configuration information and the exact evaluation split/cohort. Link checkpoints through the agreed storage location when needed.
- Keep raw competition data, environments, credentials and bulk generated files out of normal code commits. Commit code, documentation, configurations, manifests and compact result evidence.
- Agree shared split, file naming, mask encoding, coordinate and unit changes with affected owners before integration.
- Keep research decisions in Discussions, task updates in their issue, and code review in its PR. Put final decisions and artifact links back into the relevant issue.
- Zybreo coordinates integration and final acceptance; component owners review affected interfaces. Small coordination/documentation updates may be maintained directly by the coordinator; code/model changes use task branches and review.
`unet512_half_bce_20261108_220830/best_fascicle_unet.pt`

## Team responsibilities and evidence entry points
Load each image as grayscale, normalize intensities using the 1st and 99th percentiles, and resize to 512 × 512 with bilinear interpolation. Apply sigmoid to the model logits, resize the probability map back to the original image dimensions with bilinear interpolation, and threshold at **0.45**. Export the binary mask with **0** for background and **255** for fascicle foreground.

| Member / owner | Primary responsibility | Initial task | Current evidence location |
|---|---|---|---|
| Member 1 — Luciana081 | Data inventory, EDA, label checks and shared split | [#3](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/3) | [Member 1 branch](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/tree/member1/dataset-eda); acceptance/merge evidence to be linked in the issue |
| Member 2 — lli42666 | Traditional OpenCV baseline and baseline comparison | [#4](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/4) | [member2_opencv](member2_opencv/), merged [PR #2](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/pull/2) |
| Member 3 — TamHoaVo | Fascicle U-Net | [#5](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/5) | [Member 3 branch](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/tree/member3/fascicle-U-Net); acceptance/merge evidence to be linked in the issue |
| Member 4 — taharry | Aponeurosis U-Net | [#6](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/6) | Owner to link the actual code, model and results in #6 |
| Member 5 — Zybreo | Geometry, integration and competition submission | [#7](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/7) | Owner to link the initial geometry code and checks in #7; end-to-end work in #9 |

These are evidence pointers checked during organization on **2026-10-24**, not a live certification of every component. Use the issues and board for subsequent updates. A closed card, uploaded branch, merged code, successful reproduction and validated scientific result are distinct milestones.

## Current work plan

| Task | Coordination lead | Contributors | Scope / handoff |
|---|---|---|---|
| [#8 Improve segmentation](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/8) | TamHoaVo | taharry, lli42666 | Error analysis and method/preprocessing improvements → #9 and #12 |
| [#9 Integrate segmentation & geometry](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/9) | Zybreo | Luciana081; model owners provide adapters | Interfaces, units, failure handling and joint inference → #11 |
| [#10 Tuning & validation protocol](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/10) | taharry | TamHoaVo | Controlled search, agreed folds/holdout and frozen selection → #9 and #12 |
| [#11 Kaggle submission & evaluation](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/11) | Zybreo | Luciana081 | Valid submission, team identity, score and leaderboard evidence |
| [#12 Final model comparison](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/12) | lli42666 | TamHoaVo, taharry; Zybreo supplies geometry/official evidence | Comparable frozen results, figures and limitations → #13 |
| [#13 Report & presentation](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/13) | Zybreo | All members; section ownership is listed in #13 | Report source, slides, reviewed results and bonus evidence |

Existing assignee lists are retained; the coordination lead maintains the shared task record while contributors own their component deliverables. Start report structure and interface design early; final acceptance depends on the linked upstream evidence. Cross-validation is a planned option to agree in #10, not a claim of completed work.

## Course bonus evidence

The instructor listed the following optional bonuses, **+5% each**. These are evidence targets; points are awarded by the instructor, not automatically by creating a board or file.

| Instructor item | Team action | Evidence to retain | Tracking |
|---|---|---|---|
| Active Kanban board (Trello, GitHub Projects, Asana) | Use the existing GitHub Project throughout the work | Dated task updates, real status transitions, reviews and linked deliveries; a dated board snapshot for the report | [Team Kanban](https://github.com/orgs/cs8850-umud-2026/projects/2), [#13](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/13) |
| Active competition leaderboard position with team account | Make an accepted submission under the agreed team identity | Team name, submission ID/date, official score and dated leaderboard link/screenshot | [#11](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/11) |
| NeurIPS-style formatted paper draft in LaTeX | Prepare an editable draft in the requested format | LaTeX source, bibliography and successfully compiled PDF | [#13](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/issues/13) |

GitHub Projects satisfies the **tool category** of the first item. Continued, truthful use supplies the activity evidence. This cleanup is not a claim that any bonus has already been earned. Do not generate artificial updates or retroactively invent work history.

## Scientific reporting boundaries

- Distinguish exploratory reviewed-subset Dice/IoU from full-validation evaluation and official UMUD Score.
- Preserve data-split and alignment limitations; document sample counts and leakage checks.
- Segmentation quality does not by itself establish geometry accuracy. Report pixels separately from calibrated physical measurements; verify x/y spacing before physical conversion.
- Use reproducible evidence for completion claims. Local predictions alone do not establish a valid Kaggle submission or team leaderboard position.

## Immediate housekeeping

- Owners of #3–#7: attach existing code/results/review evidence to the initial delivery issues; no need to repeat already completed experiments just to populate a card.
- Leads of #8–#13: confirm the next concrete deliverable and agreed target date in the issue, then maintain status as work changes.
- All members: use this README as the starting page; follow the module-specific README for execution details.
