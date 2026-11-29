# Decisions

What was decided, in the order the data flows, and why. Each entry says what was chosen, the reason, and where it lives.
"Measured" means we checked it on the real data; the commands are in [TESTING.md](TESTING.md).

## 1. What the raw data is

Facts about `cars_train/` that the rest depends on (all measured):

- 2,151 car folders, each with `rgb/`, `pose/`, `intrinsics/` and `intrinsics.txt`; 250 views per car (one car is broken, see decision 6).
- Images are **128 x 128 RGBA** pngs (this matches the 3DiM description).
- A pose file is one line of 16 numbers: a row-major 4 x 4 **camera-to-world** matrix. The camera position is `pose[:3, 3]`.
- The camera is always **1.3 from the origin** (spread over all 537,750 views: 6e-7) and always **looks at the origin**: the rotation block is a proper rotation (`R^T R = I`, `det = +1`) and its third column `R[:, 2]` equals `-position / |position|`. World **z is up** (the camera's y axis always points toward -z).
- Cameras cover the **whole sphere, including the poles**. About 3% of views are within 18 degrees of a pole.
- **Alpha is 255 in every image** (6,000 images from 2,028 cars checked, corner pixel always opaque white). The background is already white.
- Intrinsics are not used.

## 2. What one training example is

**Choice:** `(src_img, tgt_img, d_pose, obj_id)`: two different views of the same car, source first, target second.
`__getitem__(idx)` picks the car by index and draws the two views at random inside the call.

**Why:** the model sees one view plus the camera change and must produce the other view. Listing all pairs would mean
250 x 249 = 62,250 ordered pairs per car (about 134 million in total), so pairs are sampled, never stored. One index per
car keeps every car equally likely per epoch.

**Consequence:** the random draw is right for training only. Validation and test need fixed pairs (open, see the end).
`PackedDataset` and `DLDataset` draw with the same `random.sample(views, 2)`, so the same seed gives the same pair in both.
Code: `DLDataset.__getitem__`, `PackedDataset.__getitem__`.

## 3. How the camera pose is given to the model

**Choice ("option B"):** `d_pose` is 6 numbers: the **unit vector from the origin to the source camera, then the same
for the target camera**. Not (delta azimuth, delta elevation), not the rotation matrices.

**Why:**
- Cameras go over the poles, where azimuth is undefined and elevation wraps. A unit vector has no such singularity: two cameras near a pole have nearby vectors even when their azimuths differ by 180 degrees. The tests put cameras exactly on the poles and require finite, exact, opposite directions.
- The radius is constant (1.3), so the direction is the whole camera position.
- The rotation `R` carries no extra information because the camera always points at the origin (measured, decision 1), so it is not used.

Code: `get_cam_unit_vector`. The order (source then target) is tested, because a swapped order would silently train the model on the wrong pairing.

## 4. How the images are prepared

**Choice, in this order:**
1. composite the RGBA image onto **white** (255, 255, 255) *before* resizing;
2. reduce **128 to 64** by **box (area) averaging** of 2 x 2 blocks;
3. scale to **[-1, 1]** with `x / 127.5 - 1`.

**Why:** compositing first keeps the resize from mixing in the hidden colour of transparent pixels; box averaging is the
plain area average (no ringing, no aliasing from a naive stride); [-1, 1] is the range DDPM-style work uses.
Alpha is 255 everywhere here (decision 1), so step 1 changes nothing on this data. It stays in the code, and the packer
fails if alpha is ever below 255, so the pipeline cannot be quietly wrong if the data changes.

Code: `load_rgb` (original files) and `pack_image` in `pack_dataset.py` (packed arrays).

## 5. Why the files are packed

**Problem:** one epoch opens about 4,300 pngs and 4,300 txt files, and the whole set is 537,750 + 537,750 small files.

**Choice:** pack each split once into
- `<split>_images.npy`: `[cars, views, 64, 64, 3]`, **uint8**;
- `<split>_directions.npy`: `[cars, views, 3]`, **float32**;
- `<split>_manifest.json`: what is in them and how they were made.

**Why uint8:** the images are 8-bit anyway, and uint8 is 4x smaller than float32 (6.6 GB for train instead of 26 GB),
so the whole array fits in the OS cache of a normal machine. The conversion to float happens per item, in `__getitem__`.

**The only lossy step is rounding to 8 bits after averaging.** A 2 x 2 average is a multiple of 0.25, so rounding moves a
value by at most half a grey level (0.0039 in [-1, 1]). It rounds half up, computed in integers as `(sum + 2) >> 2`, so it
is exact and does not depend on floating point. Measured: packed images differ from the original loader's by at most
0.00392. Everything else (compositing, directions) is exact.

## 6. The broken car, and what the loaders do about it

**Found by:** the test that pose names equal rgb names for every car. Car `4cce557de0c31a0e70a43c2d978e502e` has 250
poses but only 142 rgb files, and it is the only one of 2,151. Without a fix, drawing it would raise `FileNotFoundError`
in a DataLoader worker about two times in three.

**Choice, two layers:**
- an **exclusion list** (`EXCLUDED_OBJECTS` in `SRNDataset.py`) that drops the car by name. It is the only way a car can be skipped, so nothing disappears silently, and the manifest records the list used;
- `DLDataset` builds each car's view list from the **names present in both** `pose/` and `rgb/`, and asserts at least 2 views.

The packer is stricter than the loader: for every car it requires the two name lists to be identical and fails otherwise.
`tests/test_data.py` keeps checking this for every car, which is also what would catch a future bad copy or download.

## 7. How the packer works (`pack_dataset.py`)

| Choice | Why |
|---|---|
| Cars in **sorted** order, each with a **fixed slot** | the same input always gives the same bytes, whatever the number of workers or the order they finish in (tested: 1 and 2 workers give identical files) |
| Output file created on disk as a **memory map**, filled car by car | a 6.6 GB result never needs 6.6 GB of RAM |
| One car per task, several **worker processes**; the workers return a small result and the main process writes it into the car's slot | decoding is the slow part and parallelizes cleanly |
| Written under a **`.tmp` name and renamed at the end, manifest last** | a crash cannot leave a half-filled file that looks complete; a manifest next to the arrays means the run finished |
| **Fail loudly**: names match, same view count in every car, every png is RGBA 128 x 128 with alpha 255, radius 1.3 within 1e-5, directions of length 1 within 1e-6; any failure stops the run and names the car | surprises should stop the run, not become silent training noise |
| View count is **detected** and must be the same for the whole split (`--views N` additionally pins it) | nothing hard-codes 250, but a ragged val or test split stops the run |
| The split is an argument (`--split train/train_val/train_test/val/test`), `--limit N` runs the first N cars | one script for all splits, and quick trial runs |

## 8. How the packed data is loaded (`PackedDataset`)

- **Same item as `DLDataset`**: same shapes, dtypes and order, so the model code does not change.
- **The arrays are opened lazily, on first use, in the worker** (`mmap_mode="r"`), not in `__init__`. Every worker maps the file itself and the operating system shares the pages, so there is no private 6.6 GB copy per worker.
- **The memory maps are dropped when the dataset is pickled** (`__getstate__`); pickling one would copy the whole array.
- **The two slices are copied out of the map before they become tensors** (`packed_to_tensor`), because turning a read-only memory map into a tensor directly warns and can surprise. The returned tensors are private and contiguous.

**What it bought** (256-car subset, batch 32, this machine, files in the OS cache): about 3x more samples per second at
every worker count (for example 3,055 to 8,833 samples/s with 4 workers), and 0.44 ms instead of 1.76 ms for one item.
Full table in the [README](../README.md#results).

## 9. How the tests were designed

The worst failure in this pipeline is an image paired with the wrong camera, or source and target swapped: the shapes are
right, the loss goes down, and the model learns the wrong thing. No shape check can see that, so the tests do not trust
the code they check:

1. **A fake dataset where every image encodes which view it is** (a flat grey level) and every pose has a known direction. A test can then ask exactly which view the returned source image came from and which pose it came from, and require that they agree. It runs in under a second and needs no real data, so it runs anywhere. Cameras placed exactly on the poles are included.
2. **Independent re-reads**: the tests re-read the pngs and pose files with their own code (not the loader's helpers) and compare with what the loader returned.
3. **Equivalence**: the packed arrays are compared, view by view including the first and last view of each car, with the original loader's output, and the object order and view names are checked against the folders.
4. **Every test was also run against deliberately broken code** (swapped order, wrong view or car, wrong scaling, transposed or channel-reversed images, arrays opened too early, ...) to confirm it fails. One broken variant, removing an explicit copy that is redundant anyway, changes nothing observable and cannot be caught.

Tests use **a sample of cars**, not the whole dataset, except `tests/test_data.py`, which is the one deliberate full scan of
the raw poses.

## 10. The `train_val` and `train_test` splits, and fixed pairs

Two extra folders arrived next to `cars_train`: `cars_train_val` and `cars_train_test`. They are **other views of the train cars**, not the real validation and test sets. The real `cars_val` and `cars_test` (different cars) are still to come, so the names `val` and `test` are kept free for them and these two are packed as **`train_val`** and **`train_test`**. What they turned out to be (measured on the packed arrays):

- They hold **the same 2,151 cars as `cars_train`** (2,150 after the exclusion), so the split is by view, not by car. `train_val` has **10 views per car**, `train_test` has **251**. Their camera directions match none of train's for the same car (nearest is 0.005 away), so they are new views, but of cars the model has trained on. Results on them measure novel *views*, not novel *cars*; do not describe them as generalisation to unseen objects.
- **Camera layouts differ by split** (measured): `train_test` uses one layout of 251 directions for every car, so view `k` is the same camera in every car and a protocol such as "source view 0, target every other view" is well defined. `train_val` draws different views for each car. Train has 2 layouts shared by 1,246 and 904 cars.
- The same broken car is in both and is excluded by the same list. Both packed to 2,150 cars.
- The packer reads `cars_<split>/` and writes `<split>_*`, so `--split train_val` and `--split train_test` read these folders as they are. No symlinks, nothing renamed or copied, and nothing to collide with the real `cars_val` and `cars_test` later.

Evaluation needs the same pairs every run, or two runs (or two models) are compared on different questions. So:

| Decision | Reason |
|---|---|
| `PackedDataset(..., pairs_per_car=N, seed=0)` lists **N fixed pairs per car** up front; `None` keeps the random draw for training | one class, and training behaviour is unchanged |
| With `pairs_per_car` set, **one index is one pair**, so `len` is cars x N and a DataLoader covers every pair exactly once with `shuffle=False` | an evaluation pass is then a plain loop |
| The pairs of a car come from `random.Random(f"{seed}/{car name}")` only (`make_fixed_pairs`) | they do not depend on the other cars, the order, the global random state, the number of workers or the machine |
| Pairs are distinct ordered pairs of two different views; asking for more than exist fails | no repeated question counts twice |
| The item stays `(src_img, tgt_img, d_pose, obj_id)`, source first | the same code consumes train, val and test items |

The default for how many pairs to use is **not decided here**: `train_val` has 90 ordered pairs per car and `train_test` 62,750, so `N` is
the caller's choice (for example 1 pair per car for a quick validation loss, more for the final test numbers).

## 11. The real `val` and `test` (unseen cars), and the 512 px test images

`cars_val` (352 cars) and `cars_test` (704 cars) arrived after the two extra-view folders. Checked on the folder listings and again on the manifests:

- **No car is in more than one split.** train, `train_val`, `train_test`, val and test have 0 car IDs in common across every pair, except that `train`, `train_val` and `train_test` are the same 2,151 cars by design. So val and test are evaluation on **unseen cars**.
- Neither has the broken car, so both keep all their cars (352 and 704). Both have 251 views per car, one camera layout shared by all cars, and directions a median 4.6 degrees from the nearest train direction.
- **`cars_test` images are 512 x 512, every other split is 128 x 128.** The packer refused them (size check), as designed. The decision: `--src-size 512` is an explicit opt-in, and the size is checked for the whole split (a single png of another size still stops the run). The reduction is the same operation as before at a different factor, an **8 x 8 box average** of the 0-255 values, rounded half up in integers, straight to 64 x 64. The manifest records `source_size` and the `resize` text. The reference loader `DLDataset` now uses a kernel of `size / 64`, so it works for both sizes.
- **Train output is unchanged by this** (the first 6 train cars repacked byte-identical).
- **Risk, not measured:** train, val and the rest were reduced from 128 px renders (we do not know how those were made from the 512 px originals), the test images from 512 px directly. A difference in sharpness between test and the other splits is possible. It could only be measured by comparing the same car at both sizes, and no car exists at both sizes here.

## What is still open

- **How many fixed pairs, and which test protocol.** `pairs_per_car` is there (decision 10), but the number of pairs per car, and whether the test should instead be one fixed source view against every other view, is a choice for the evaluation code, not made here.
- **Possible sharpness difference between test (512 px source) and the other splits (128 px source).** See decision 11; not measured.
- **The cost against the training step is unknown.** `tools/time_save_test.py --step-time <seconds>` prints whether the loader delivers a batch faster than the step consumes it. At 4 workers the new loader needs 3.6 ms per batch of 32 and the old one 10.5 ms, so the loader is the bottleneck only if a step takes less than that.
- **Cold or shared file systems are not measured.** The timings are on a local SSD with the files already cached; the old loader should lose more on a cold network file system.
- **Camera layout is shared between cars (measured on the packed directions).** Train has only **2 distinct layouts**: 1,246 cars use one and 904 the other, identical view for view. Test has **one layout** (the same 251 directions for all 2,150 cars). Val has a different set of 10 for every car. So in train the 250 cameras repeat across cars, and in test "view k" is the same camera for every car.

## Appendix: original working notes (kept as written)

`notes.md`, before this repository was reorganized:

```text
cat cars_train/100715345ee54d7ae38b52b4ee9d36a3/pose/000000.txt:
-0.5042614340782166 -0.37587812542915344 0.7774547934532166 -1.0106911659240723
-0.8635510206222534 0.21949009597301483 -0.4539864957332611 0.5901824235916138 
-5.96046447753903e-08 -0.9002998471260071 -0.43527036905288696 0.5658514499664307 
0.0 0.0 -0.0 1.0

0.49751347303390503 -0.5331316590309143 0.6842886805534363 -0.889575183391571
-0.8674562573432922 -0.3057679533958435 0.39246100187301636 -0.5101994872093201
1.6391277313232422e-07 -0.7888451814651489 -0.6145920753479004 0.7989696860313416
-0.0 0.0 -0.0 1.0

| r11 r12 r13 | c1 |
| r21 r22 r23 | c2 |
| r31 r32 r33 | c3 |
|  0   0   0  | 1  |

pose[:3, 3] 

R's are not that important as camera is always pointing to the center.


4cce557de0c31a0e70a43c2d978e502e has 250 poses but only 142 rgb files, and it's the only one of 2,151 objects like that.
```
