# FreeFlow roadmap

FreeFlow aims to be a free, self-hosted, Apache-2.0 alternative to Roboflow: upload, annotate, version, train and
label with model help, on your own machine and your own free GPU quota.

This document has three parts:

1. **[What changes](#2-aligning-what-exists-with-roboflow)** in what is already built, where it differs from Roboflow.
2. **[What comes next](#4-releases)**, release by release, each with a definition of done.
3. **[How the larger pieces work](#5-design-cloud-training-on-kaggle-and-colab)**: cloud training, assisted labeling, teams, and the five project types.

Status: plan. Nothing here is built unless the text says so.

---

## 1. Decisions

| # | Decision | Choice |
|---|---|---|
| D1 | Order of work | UI parity, then training, then assisted labeling |
| D2 | Audience of v1.0 | Small teams: workspaces, roles, annotation jobs, review |
| D3 | Access to Kaggle and Colab | A separate `freeflow-runner` on the user's machine, using the CLIs they are already logged in to. The server never stores Kaggle or Google credentials |
| D4 | Project types | All five: object detection, instance segmentation, classification, semantic segmentation, keypoints |
| D5 | Scheduling of types | One generic annotation schema now. Detection goes all the way through first; the other types follow in waves, each shipped end to end |
| D6 | Training models | RF-DETR (Apache-2.0 sizes) by default. Ultralytics YOLO is a separate opt-in recipe with an AGPL notice |
| D7 | Assisted labeling | Optional local service for interactive help; whole-dataset Auto Label runs through the same Kaggle/Colab runner |
| D8 | Compatibility | Copy Roboflow's concepts and screens. Keep FreeFlow's API names and keyboard shortcuts where they already work |
| D9 | Unlabeled images in a version | Left out by default, with the count shown and a switch to include them |
| D10 | Existing images with zero boxes | Migrate to `unannotated`, with a bulk "Mark null" action |
| D11 | Accounts | The first user is the admin; everyone else joins through an invite link |

Choices that are still open are in [section 10](#10-open-decisions).

---

## 2. Aligning what exists with Roboflow

### 2.1 What already matches

Keep these as they are:

| Area | FreeFlow today |
|---|---|
| Versions are frozen snapshots | Classes, boxes, splits and config are copied at creation; the seed is recorded |
| Step order | Split, then preprocessing on every split, then augmentation on `train` only, stacked with random values |
| Originals are kept next to augmented copies | Same meaning as Roboflow's "Maximum Version Size" |
| Default split | 70 / 20 / 10 |
| Export layout | `train/`, `valid/`, `test/` folders |
| Deleting a class deletes its annotations | Same behaviour; the UI still needs a confirmation with the count |
| Repeat previous annotations | `R` in both |

### 2.2 Data model and dataset quality

| # | FreeFlow today | Roboflow | Change | Release |
|---|---|---|---|---|
| A1 | An image with no boxes may be unlabeled or confirmed empty; the two look the same | "Unannotated" and "Null" are different. Unlabeled objects are learned as background | Add `annotation_state`: `unannotated`, `annotated`, `null`. Add Mark Null (`N`) | 0.2 |
| A2 | Every image in the project enters a version | Only images added to the Dataset do | Leave out `unannotated` images by default and show how many (D9). New config field `include_unannotated`, default `false` | 0.2 |
| A3 | Images without a split get one at version creation, but it is not saved on the image. With another seed, one image can be in `train` in v1 and `test` in v2 | The split belongs to the image; "Rebalance" changes it explicitly | Save the assigned split on the image. Add `POST /projects/{id}/splits/rebalance` with modes `rebalance` (move as few as possible) and `shuffle` | 0.2 |
| A4 | No labeling stage | Unassigned, Annotating, Review, Dataset | Add `stage` to images, driven by annotation jobs | 0.2 schema, 0.4 UI |
| A5 | Annotations are `x, y, w, h` only | Boxes, polygons, masks, keypoints, class tags | One generic annotation table ([section 3](#3-target-data-model)) | 0.2 |
| A6 | Annotations have no origin | Annotation history, model-made labels | Add `source`, `created_by`, `model_id`, `confidence` | 0.2 |
| A7 | Saving replaces all boxes of an image; the last save wins | Jobs keep people out of each other's way | Add a revision number per image; a stale save returns `409` instead of overwriting | 0.2 |
| A8 | A project belongs to one user | Workspace, members, roles | `workspaces` and `memberships`; projects move to a workspace | 0.2 schema, 0.4 UI |
| A9 | Classes can be added and deleted | Also rename, merge (rename two to the same name) and lock | `PATCH` class, merge endpoint, project-level lock | 0.3 |
| A10 | Images have no tags or batch | Tags, upload batches | `tags`, `batches`; every upload creates a batch | 0.2 schema, 0.3 UI |
| A11 | No API to delete an image, or to rename or delete a project | All available | Add the endpoints, with confirmation in the UI. Built versions keep their own copy of the data | 0.3 |

A2 and A3 matter most. They affect model quality and the comparison between versions, so they come before training.
Versions that are already built are not changed by any of this, and still rebuild to the same bytes.

### 2.3 Versions and export

| # | FreeFlow today | Roboflow | Change | Release |
|---|---|---|---|---|
| B1 | Auto-orient and resize are off unless requested | Both on by default | The **UI form** starts with auto-orient on and resize 640x640. API defaults stay as they are (D8) | 0.3 |
| B2 | `copies_per_image: 2` | "3x" | The UI shows "3x" and the resulting image count; the API keeps `copies_per_image` | 0.3 |
| B3 | Resize: stretch, fit with padding, fill with center crop | Also "fit within" (no padding) and reflected edges | Add `fit_within` and `fit_reflect`; offer black and white as padding presets | 0.3 |
| B4 | Preprocessing: auto-orient, resize, grayscale | Also auto-contrast, static crop, dynamic crop, isolate objects, tile, modify classes, filter null, filter by tag, random sample | 0.3: modify classes, filter null, filter by tag, tile. Later: the rest | 0.3+ |
| B5 | Augmentation: flips, rotation, brightness, mosaic | Also 90° rotate, crop, shear, grayscale, hue, saturation, exposure, blur, noise, camera gain, motion blur, cutout, and box-level variants | 0.3: 90° rotate, crop, shear, hue, saturation, exposure, blur, noise, cutout. Later: box-level variants, camera gain, motion blur | 0.3+ |
| B6 | No preview | Every step previews on a sample image | `POST /projects/{id}/versions/preview` returns one processed image with boxes | 0.3 |
| B7 | Identical outputs are kept | Duplicate outputs are removed | Skip an augmented copy whose content hash already exists in the version; record the number in `stats` | 0.3 |
| B8 | The labeler's export links return `401`: a plain link cannot carry the bearer token | Download link plus a copyable code snippet | Exports become jobs: `POST /versions/{id}/exports`, the zip is written to MinIO, and the API returns a presigned URL. The UI shows zip, `curl` and Python | 0.1.1 fix, 0.3 final |
| B9 | Project export holds every image in memory | Exports are built in the background | Same export job; streams instead of buffering | 0.3 |
| B10 | COCO, YOLO, VOC | 40+ formats | Add per project type as each wave lands. No target number | 1.x |

### 2.4 Labeler and application shell

| # | FreeFlow today | Roboflow | Change | Release |
|---|---|---|---|---|
| C1 | No URLs: a page reload logs out and returns to the start | Every page has an address | Add a router and a session in an `HttpOnly` cookie. Bearer tokens stay for API use | 0.3 |
| C2 | Three screens: login, projects, labeler | Upload, Annotate, Dataset, Versions, Health Check, Models | New project shell ([section 4, 0.3](#03-detection-ui)) | 0.3 |
| C3 | The active class is chosen before drawing | A class picker opens on the new box: type to filter or create, Enter to accept | Add the picker. Keep `1`-`9` and "draw with the active class" as the fast path | 0.3 |
| C4 | Fixed fit-to-window view | Zoom, pan, reset | Wheel zoom, space-drag to pan, `+`, `-`, `0` | 0.3 |
| C5 | Boxes have no list | Annotation list with classes, layers, visibility | Side list: select, hide, change class, reorder | 0.3 |
| C6 | `R` replaces the current boxes without asking and does not rescale | Asks first; scales when image sizes differ | Do both | 0.3 |
| C7 | The image list loads the whole project in one response | Paged and searchable grid | Cursor pagination and filters on `GET /projects/{id}/images` | 0.3 |
| C8 | No dataset statistics | Health Check: class balance, sizes, missing and null counts, objects per image, heatmap | Health page and `GET /projects/{id}/health` | 0.3 |

**Shortcuts (D8).** Existing keys do not change: `A`/`D` and the arrows move between images, `1`-`9` pick a class, `R`
repeats, `Del` deletes, `Esc` deselects, `Ctrl+Z` and `Ctrl+Shift+Z` undo and redo. Free keys take Roboflow's meaning:

| Key | Action | Same in Roboflow |
|---|---|---|
| `B` / `P` / `U` | Box / polygon / brush | Yes |
| `S` | Smart select | Yes |
| `N` | Mark null | Yes |
| `H` | Hide annotations | Yes |
| `V` | Select and drag | No (`D`, taken by "next image") |
| `0` | Fit to window | Yes |
| `Shift+A` / `Shift+R` / `Shift+U` | Review: approve / reject / undo | No (`A`, `R`, `U`) |

The key map currently ignores Shift for letters, so `Shift+A` would go to the previous image. That is fixed along with the review keys.

---

## 3. Target data model

One migration series in 0.2, so that later project types add code and not schema redesigns.

```
workspaces ─┬─ memberships ── users
            ├─ invites
            ├─ api_keys            scoped, revocable, stored hashed
            ├─ runners             scoped token, last seen, capabilities
            └─ projects            type, class lock, review on/off
                 ├─ label_classes  (+ keypoint skeleton)
                 ├─ batches ── images   annotation_state, stage, split, revision, tags
                 │                └─ annotations
                 ├─ annotation_jobs     labeler, reviewer, instructions, status
                 ├─ dataset_versions ── exports
                 │        └─ training_runs ── models ── evaluations
                 └─ label_runs          Auto Label: model, prompts, thresholds
```

**Annotations**

| Column | Notes |
|---|---|
| `kind` | `box`, `polygon`, `mask`, `keypoints`, `tag` |
| `x, y, w, h` | Bounding box of every geometric kind, so lists, statistics and box exports never parse geometry. Null for `tag` |
| `geometry` | JSONB: polygon rings, RLE mask, or keypoints with visibility. Null for `box` and `tag` |
| `z` | Layer order |
| `source` | `human`, `import`, `model` |
| `created_by`, `model_id`, `confidence` | Provenance |

`version_sources.boxes` gets the same generalisation as a new column. Existing rows are still read in the old form, which keeps built versions reproducible.

**Jobs.** `jobs.version_id` is required today. It becomes a generic `(kind, subject_id)`, so exports, training and Auto Label use the same queue, leases, heartbeats and retries.

**Migrating existing data**

| Existing row | Becomes |
|---|---|
| User | Owner of a personal workspace |
| Project | Object detection project in that workspace |
| Image with boxes | `annotated`, stage `dataset` |
| Image without boxes | `unannotated`, stage `unassigned` (D10) |
| Saved split | Kept |
| Annotation | `kind = box`, `source = human` |

No image or annotation is removed. The migration prints the count of each group.

**Importing empty images.** An image listed in COCO without annotations, or with an empty YOLO or VOC label file, is
`null`. An image with no label file at all is `unannotated`.

---

## 4. Releases

Every release keeps the project's rules: a numbered requirement and Gherkin scenario per behaviour, the existing
coverage thresholds, and `scripts/check-all.sh` passing.

| Release | Theme | Size |
|---|---|---|
| [0.1.1](#011-fixes) | Export fix and CI | S |
| [0.2](#02-foundation) | Schema, annotation state, stable splits | L |
| [0.3](#03-detection-ui) | Detection UI | XL |
| [0.4](#04-teams) | Teams | L |
| [0.5](#05-training-on-kaggle) | Training on Kaggle | L |
| [0.6](#06-training-on-colab-and-evaluation) | Training on Colab, evaluation | M |
| [0.7](#07-interactive-assistance) | Label Assist and Smart Select | L |
| [0.8](#08-auto-label) | Auto Label | M |
| [1.0](#10-stable-detection) | Stable detection for small teams | M |
| [1.1 to 1.4](#11-to-14-more-project-types) | The other four project types | L each |

### 0.1.1 Fixes

- Export from the labeler works: fetch with the token and save the file, until B8 replaces it.
- GitHub Actions runs `scripts/check-all.sh` on every pull request.

**Done when** a browser test downloads and opens a zip in each format, and a failing check blocks a pull request.

### 0.2 Foundation

- The [target data model](#3-target-data-model) and its migration (A1, A4 to A8, A10).
- Null and unannotated in the API, importers, exporters and version builder (A1, A2).
- Saved splits and rebalance (A3).
- Generic job queue.
- Every existing endpoint checks access through workspace membership.

**Done when**

- A 0.1 database with real data upgrades, and the row counts match before and after.
- A version built before the upgrade rebuilds to identical bytes after it.
- Two versions with different seeds never put the same image in different splits, unless a rebalance ran between them.
- A stale save returns `409`, and nothing is lost.

### 0.3 Detection UI

The pages follow Roboflow's project navigation:

| Page | Contents |
|---|---|
| **Upload** | Images, folders and dataset zips in one drop area. Batch name, tags, split. Import problems shown per file |
| **Annotate** | Board with Unassigned, Annotating and Dataset columns. Review appears in 0.4 |
| **Editor** | C3 to C6: class picker, zoom, annotation list, mark null |
| **Dataset** | Paged grid. Filter by split, class, tag, state, file name, size and number of annotations. Bulk split, tag, mark null, delete |
| **Health Check** | Class balance per split, image sizes, null and unannotated counts, objects per image, heatmap. Clicking a bar opens the matching images |
| **Versions** | Five steps: source images, split, preprocessing, augmentation, create. Live preview, image count, build progress, export dialog |
| **Classes** | Rename, merge, recolour, lock, delete with the number of affected annotations |

Search uses Roboflow's syntax where the filter exists: `class:helmet -class:vest split:train tag:night min-width:1000`.
Semantic search needs embeddings and comes [later](#8-after-14).

**Done when** a new user can go from an empty project to a downloaded YOLO version without the API, and the Dataset page stays responsive with 50,000 images.

### 0.4 Teams

- **Workspaces, invite links and roles** ([section 7](#7-design-teams)).
- **Annotation jobs:** a batch or selection, a labeler, an optional reviewer, written instructions.
- **Review:** approve, reject with a comment, approve all. On or off per project. When off, finished jobs go straight to Dataset.
- **Image comments and annotation history.**
- **Network access:** a documented compose profile with a TLS proxy in front of the app and MinIO. Today both listen on `127.0.0.1`, so teammates cannot connect.

**Done when** three people on three machines can label, reject, fix and approve one batch over HTTPS, and an automated test proves for every endpoint that a labeler cannot reach images outside their jobs.

### 0.5 Training on Kaggle

- `freeflow-runner`, the Models page, and RF-DETR detection ([section 5](#5-design-cloud-training-on-kaggle-and-colab)).
- Checkpoint choice: public COCO weights, or a previous model of the same project.
- Weights, ONNX file, metrics, logs and the exact configuration stored with the version.

**Done when** one real Kaggle run goes from "Train" to a stored model with no manual step, and tests with a fake CLI cover quota exhausted, expired login, failed notebook, runner restart and lost network.

### 0.6 Training on Colab, and evaluation

- The Colab backend, with live metrics.
- Evaluation on the `test` split: mAP, precision, recall, F1 by confidence threshold, recommended threshold, per-class results, confusion matrix. Clicking a cell opens the images behind it.
- Comparison of models trained on the same version.
- The opt-in Ultralytics recipe.

**Done when** the same version trains on both platforms and the two models can be compared on one page.

### 0.7 Interactive assistance

- `freeflow-assist`, an optional container ([section 6](#6-design-assisted-labeling)).
- **Smart Select** (`S`): click an object and get a box, using SAM 2.1.
- **Label Assist:** a model trained in FreeFlow suggests boxes on the open image.

**Done when** both work on a CPU-only machine, and suggestions are never saved without an explicit accept.

### 0.8 Auto Label

- Label a batch from text prompts or with your own model, as a runner job.
- Preview on four images, set a threshold per class, then run.
- Results wait for a person to approve them.

**Done when** a 1,000-image batch is labeled on Kaggle, reviewed and turned into a version, and every label shows which model made it.

### 1.0 Stable detection

- Python SDK and CLI: upload, version, export, train, download weights.
- Backup and restore for Postgres and MinIO, tested by restoring.
- Documented upgrade path and a stable, versioned API.
- A prediction endpoint in `freeflow-assist`, and a "use this model" page with ONNX sample code.

### 1.1 to 1.4 More project types

Each type ships with its editor, import and export, augmentation, health statistics, training, evaluation and assistance.

| Release | Type | Editor | Formats | Training | Assistance |
|---|---|---|---|---|---|
| 1.1 | Instance segmentation | Polygon, brush, convert between shapes | COCO segmentation, YOLO segmentation | RF-DETR-Seg | SAM 2.1 masks |
| 1.2 | Classification, single and multi-label | Tag panel, number keys | Folder per class, CSV | An Apache or BSD backbone from torchvision or timm | Own model, CLIP-style prompts |
| 1.3 | Semantic segmentation | Brush, polygon | PNG masks, COCO segmentation | Permissively licensed model, chosen at the start of 1.3 | SAM 2.1 masks |
| 1.4 | Keypoints | Skeleton editor, visibility | COCO keypoints, YOLO pose | RF-DETR Keypoint | Own model |

Instance segmentation goes first because Smart Select already produces masks and its models are Apache-2.0 in every size.

---

## 5. Design: cloud training on Kaggle and Colab

### 5.1 Shape

```
 browser ──▶ FreeFlow server ◀── HTTPS, runner token ── freeflow-runner (user's machine)
              queue · versions                             │  uses the user's own CLI logins
              models · metrics                             ├─▶ kaggle CLI ─▶ private dataset + notebook, 2x T4
                                                           └─▶ colab CLI  ─▶ runtime ─▶ train ─▶ stop
```

The version-building worker cannot do this job: it sits on an internal Docker network with no internet access, and
that isolation should stay. The runner is a separate Python package that only makes outgoing connections.

**Setup:** `uv tool install freeflow-runner`, `freeflow-runner login <server>`, `freeflow-runner start`.
`freeflow-runner doctor` checks both CLIs, their logins and the connection to the server.

### 5.2 Rules

1. **Credentials stay with the user.** The runner calls the installed CLIs. It never reads, sends or logs their tokens.
2. **The server cannot send code.** Training scripts ship inside the runner package. The server sends a recipe name and validated parameters, so a compromised server cannot run commands on a user's machine.
3. **Your run, your quota.** A run only goes to a runner registered by the person who started it.
4. **Images leave the machine only with consent.** The first run in each project states that the dataset will be uploaded to Kaggle or Colab, and asks.
5. **One account per person.** Colab forbids using several accounts to get around limits. FreeFlow will not rotate accounts.
6. **Downloaded weights are untrusted.** The server stores them. Only the ONNX file is ever loaded.

### 5.3 The two platforms

| | Kaggle | Colab |
|---|---|---|
| CLI | [`kaggle`](https://github.com/Kaggle/kaggle-cli), Apache-2.0 | [`colab`](https://github.com/googlecolab/google-colab-cli), Apache-2.0 |
| Login | `kaggle auth login`, or an API token | `colab` OAuth, kept in the system keyring |
| GPU | `NvidiaTeslaT4`: two T4s | `--gpu T4`, `L4`, `A100`, ... |
| Cost | Free, about 30 GPU hours a week | Free tier heavily restricted; paid compute units recommended |
| Longest run | 12 hours | 12 hours; up to 24 on Pro+ |
| Live metrics | No log command documented: status only, metrics at the end | Yes, from `colab exec` output |
| Cancel | No cancel command documented; the UI links to the notebook page | `colab stop` |
| Runner on Windows | Yes | Only inside WSL; the CLI supports Linux and macOS |

Kaggle comes first because it is free, runs unattended, and does not need the runner to stay connected.

### 5.4 Kaggle run

1. Download the version export through a presigned URL and check its hash.
2. `kaggle datasets create`: a **private** dataset, the CLI's default. Reuse it when the version was uploaded before.
3. Wait for `kaggle datasets status` to report ready.
4. Write the notebook and `kernel-metadata.json` with `is_private: true`, `enable_gpu: true`, `machine_shape: NvidiaTeslaT4` and the dataset as source.
5. `kaggle kernels push --timeout <limit>`. The limit is set by the user and protects their weekly quota.
6. Poll `kaggle kernels status` with increasing intervals.
7. `kaggle kernels output`, check the result, upload it to FreeFlow.
8. Offer to delete the private dataset. Never delete it without asking.

The notebook needs no secrets, because the runner moves all data in and out. After a restart, the runner finds the run by its notebook name and continues at step 6.

### 5.5 Colab run

1. `colab new -s ff-<run> --gpu T4`
2. `colab upload` the export and the script, then `colab install` the pinned requirements.
3. `colab exec --timeout 0`. The script prints one JSON line per epoch; the runner forwards it to the Models page.
4. `colab download` the results, including the best checkpoint after each improvement, so a lost runtime does not lose everything.
5. `colab stop`, always, including after errors. On start, the runner looks for its own `ff-` sessions that were left behind.

The runner does not use `colab ssh`. Colab's FAQ lists SSH and other remote control among the activities it may
terminate on free runtimes. Whether `colab exec` on the free tier counts is not stated, so the UI says that free
Colab runs may be stopped at any time.

### 5.6 Models and licences

| Recipe | Licence | Status |
|---|---|---|
| RF-DETR Nano, Small, Medium, Large | Apache-2.0 | Default: Small |
| RF-DETR-Seg, all sizes; RF-DETR Keypoint | Apache-2.0 | Releases 1.1 and 1.4 |
| RF-DETR Atto, Femto, Pico, XL, 2XL (`rfdetr[plus]`) | Roboflow PML 1.0 | Not offered |
| D-FINE | Apache-2.0 code; weights to be checked | Candidate for a small model |
| Ultralytics YOLO | AGPL-3.0 or commercial | Opt-in recipe in a separate package. The licence notice must be accepted before each project's first run. FreeFlow never imports it |

Before a run starts, the UI shows image count, model, epochs, time limit and, once earlier runs exist, an estimate
based on them. It does not show an estimate it has no data for.

---

## 6. Design: assisted labeling

### 6.1 Three features, one rule

| Feature | Scope | Runs on | Release |
|---|---|---|---|
| **Smart Select** | One object, by click | Local `freeflow-assist` | 0.7 |
| **Label Assist** | Open image, your trained model | Local `freeflow-assist` | 0.7 |
| **Auto Label** | A whole batch, text prompts or your model | Kaggle or Colab, through the runner | 0.8 |

The rule: **a model suggests, a person accepts.** Suggestions are drawn differently from saved annotations. Accepted
ones keep `source = model`, the model and the confidence.

### 6.2 `freeflow-assist`

- An optional compose profile. FreeFlow works fully without it, and the buttons then explain how to turn it on.
- ONNX Runtime on CPU by default, with a CUDA image as an option.
- No database access. It receives an image URL and returns shapes: `POST /segment`, `POST /predict`, `GET /models`.
- SAM image features are computed once when an image opens and then cached, so later clicks only run the small decoder.
- The HTTP contract is documented, so others can plug in their own model server, as with Label Studio's ML backends.

### 6.3 Label Assist flow

Choose a model, choose and rename its classes to match the project, set the confidence, then move through images with
suggestions appearing on each. Accept all, accept one, edit, or discard. A suggestion that overlaps an existing box
of the same class with IoU of at least 0.5 is skipped, as in Roboflow.

### 6.4 Auto Label flow

1. Pick a batch and a model, and describe each class. The class `umbrella` can search for "green umbrella".
2. Preview four images. This uses the local service when it is running, to avoid a cloud session for each try.
3. Adjust the threshold per class.
4. Choose what happens to existing annotations: keep (default), merge, or replace. Replace asks for confirmation with the count.
5. Run it. Results arrive as a job in Review, or in Annotating when review is off. They never go straight to Dataset.

### 6.5 Models and licences

| Model | Use | Licence | Plan |
|---|---|---|---|
| SAM 2.1 | Click to shape | Apache-2.0 | Default |
| Grounding DINO tiny | Text to boxes | Apache-2.0 | Default candidate |
| OWLv2 base | Text to boxes | Apache-2.0 | Default candidate |
| Florence-2 base | Text to boxes | MIT | Alternative |
| SAM 3 | Text to masks | Custom SAM License, gated download | Opt-in: the user accepts Meta's terms and uses their own access. Never bundled |
| YOLO-World, YOLOE | Text to boxes | GPL-3.0, AGPL-3.0 | Not used |

The default text model is chosen in 0.8 by measuring both candidates on the same small public dataset.

---

## 7. Design: teams

| Permission | Admin | Reviewer | Labeler |
|---|---|---|---|
| Label images in assigned jobs | ✓ | ✓ | ✓ |
| Submit own jobs | ✓ | ✓ | ✓ |
| Assign jobs, approve and reject | ✓ | ✓ | |
| Upload, delete, export | ✓ | | |
| Create versions, start training | ✓ | | |
| Manage classes, members, API keys, settings | ✓ | | |

- The three roles match Roboflow's defaults. Custom roles are not planned before 1.0.
- **Accounts (D11):** registration closes after the first account. Admins create invite links that expire, work once and carry a role. No mail server is needed. Existing installations keep their users; the upgrade asks who becomes admin.
- **Password reset** without email: an admin creates a single-use reset link.
- **Job changes check the current stage first,** so two people cannot move the same job in different directions.
- **Presigned image URLs** work for anyone who has them until they expire. For team servers their lifetime is shortened.
- **Audit log** of deletes, exports, role changes and training runs.

---

## 8. After 1.4

Not scheduled. Listed so that earlier work does not block them.

- **Active learning:** send low-confidence predictions from a deployed model back as a new batch.
- **Semantic and similar-image search** with image embeddings in `pgvector`.
- **Video upload** with frame sampling, keeping frames of one video in one split.
- **Import from S3 and Google Cloud Storage.**
- **Public dataset pages** for sharing and copying a project, starting with export to the Hugging Face Hub.
- **More runners:** a local GPU first, since the runner design already allows it.
- **Workflows:** a small pipeline builder, only if users ask for it.

**Not planned:** billing, hosted inference, edge device management, neural architecture search.

---

## 9. Risks

| Risk | Handling |
|---|---|
| Five types and teams stretch the project too thin | Types ship one at a time after 1.0. A wave starts only when the one before it is complete |
| Kaggle or Colab change their CLI or rules | Pinned CLI versions, one adapter per platform, `doctor`, and export to train elsewhere always works |
| Terms of service for automated Colab use | Own account, no SSH, clear notice. Re-read the terms before 0.6 is released |
| Free quota wasted by failures | Time limit on every run; validate the dataset and run one batch before the full training |
| Tests cannot use real GPUs | Fake CLIs in the test suite; one real run per platform before each release |
| The 0.2 migration touches every table | Tested on a copy of real data, with row counts and a backup step in the release notes |
| Licences of model weights change | A licence file per recipe, checked at release |
| Opening the server to a team widens the attack surface | TLS profile, closed registration, login rate limits and per-endpoint access tests before 0.4 is released |

---

## 10. Open decisions

Each has a default and will use it unless changed before the release named.

| # | Question | Default | Needed by |
|---|---|---|---|
| O1 | Review on or off for new projects? | Off for a one-person workspace, on otherwise | 0.4 |
| O2 | Which TLS proxy to document? | Caddy | 0.4 |
| O3 | Can reviewers start training? | No, as in Roboflow's default roles | 0.4 |
| O4 | Keep private Kaggle datasets after a run? | Keep, so the next run skips the upload; show their size | 0.5 |
| O5 | How is the Ultralytics recipe distributed? | Separate repository under AGPL-3.0 | 0.6 |
| O6 | Are SAM weights bundled or downloaded on first use? | Downloaded, with a checksum | 0.7 |
| O7 | Which semantic segmentation model? | Decide with measurements | 1.3 |

---

## 11. Sources

Roboflow behaviour was read from its documentation in December 2026, partly through archived copies of the same
pages. Plan limits and prices change and are not relied on here.

- Roboflow docs: [create a version](https://docs.roboflow.com/datasets/versions/dataset-versions/create-a-dataset-version) ·
  [preprocessing](https://docs.roboflow.com/datasets/versions/dataset-versions/image-preprocessing) ·
  [augmentation](https://docs.roboflow.com/datasets/versions/dataset-versions/image-augmentation) ·
  [annotation editor](https://docs.roboflow.com/datasets/annotate/annotate/use-roboflow-annotate) ·
  [shortcuts](https://docs.roboflow.com/datasets/annotate/annotate/use-roboflow-annotate/keyboard-shortcuts) ·
  [team labeling](https://docs.roboflow.com/datasets/annotate/annotate/team-collaboration) ·
  [Label Assist](https://docs.roboflow.com/annotate/ai-labeling/model-assisted-labeling) ·
  [Auto Label](https://docs.roboflow.com/datasets/annotate/annotate/ai-labeling/auto-label) ·
  [search](https://docs.roboflow.com/datasets/manage/manage-datasets/dataset-search) ·
  [classes](https://docs.roboflow.com/datasets/manage/manage-datasets/manage-classes) ·
  [training](https://docs.roboflow.com/models/train/train-a-model) ·
  [evaluation](https://docs.roboflow.com/train/evaluate-trained-models) ·
  [roles](https://docs.roboflow.com/platform/enterprise-features/role-based-access-control)
- Kaggle: [CLI kernels](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) ·
  [kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md) ·
  [notebook limits](https://www.kaggle.com/docs/notebooks) · [GPU quota](https://www.kaggle.com/docs/efficient-gpu-usage)
- Colab: [CLI](https://github.com/googlecolab/google-colab-cli) · [FAQ](https://research.google.com/colaboratory/faq.html)
- Licences: [RF-DETR](https://github.com/roboflow/rf-detr) · [SAM 2](https://github.com/facebookresearch/sam2) ·
  [SAM 3](https://github.com/facebookresearch/sam3/blob/main/LICENSE) ·
  [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) ·
  [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) ·
  [Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
