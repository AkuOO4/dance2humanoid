# Third-party software, models and data

This repository's own code is released under the MIT licence ([LICENSE](LICENSE)). The repository does **not**
include or redistribute the components below, with one exception: `patches/wbt-beta2.patch` contains short parts of
the tracker's code, whose notices are at the end of this file. `scripts/setup/fetch_third_party.sh` and the steps in
[docs/setup.md](docs/setup.md) download each component from its source, under its own licence, which you must
accept. Pinned versions are in [versions.md](versions.md).

The terms below are summaries read from each project's licence file or model card on 2026-12-12 and 2026-12-14.
They are not legal advice; the licence texts govern. "Not checked" means no licence file was found and the terms
were not confirmed.

## Code

| Component | Used for | Licence |
| --- | --- | --- |
| Isaac Sim 6.0.1 | simulation | NVIDIA Isaac Sim licence (proprietary EULA; acceptance via `OMNI_KIT_ACCEPT_EULA`) |
| Isaac Lab 3.0.0-beta2 | RL framework | BSD-3-Clause |
| rsl-rl-lib 5.0.1 | PPO | BSD-3-Clause |
| whole_body_tracking (BeyondMimic), Wenkai-Dong Isaac Lab 3.0 port | tracking task, train/play scripts | MIT (its `LICENCE` file); `scripts/play.py` and `scripts/train.py` carry Isaac Lab's BSD-3-Clause header. `patches/wbt-beta2.patch` modifies it |
| ViMoS (AKCIT-RL) | wrapper around GENMO and GMR | no licence of its own ("see the LICENSE files in each submodule") |
| GENMO (NVIDIA) | body motion fallback | NVIDIA License, non-commercial |
| GVHMR (Zhejiang University) | camera, gravity and foot contacts | educational, research and non-profit use only; modifications must be open source and non-commercial |
| GMR (General Motion Retargeting) | SMPL-X → G1 | MIT |
| SAM 3D Body (Meta) | body pose | SAM License (code and weights) |
| MHR (Meta Momentum Human Rig) | SAM 3D Body's body model | Apache-2.0 |
| DINOv3 code (fetched by `torch.hub` for SAM 3D Body) | backbone code | DINOv3 License |
| MoGe (Microsoft; installed in the SAM 3D Body venv from github.com/microsoft/MoGe) | focal length | MIT; its DINOv2 modules Apache-2.0 |
| WiLoR | hand pose (Phase 3 demo only) | CC BY-NC-ND 4.0 |
| dex-retargeting, dex-urdf | hand retargeting (not used yet) | MIT |
| ultralytics (YOLOv8, used by GVHMR/GENMO and WiLoR) | person and hand detection | AGPL-3.0 |
| FastAPI, uvicorn | studio web server | MIT, BSD-3-Clause |
| PyTorch, NumPy and other PyPI packages | everywhere | their own permissive licences (see `versions/*-freeze.txt` for the exact set) |

## Model files and robot descriptions

| Model | Licence |
| --- | --- |
| SMPL-X, SMPL, MANO (MPI) | non-commercial scientific research only; no redistribution; registration required |
| GENMO checkpoint `s050000.ckpt` | NVIDIA License, non-commercial |
| GVHMR, ViTPose-H, HMR2, YOLOv8x checkpoints (`camenduru/GVHMR` on Hugging Face) | as their projects (GVHMR non-commercial; YOLOv8 AGPL-3.0); not checked individually |
| SAM 3D Body `facebook/sam-3d-body-dinov3` | SAM License (gated) |
| MoGe-2 `microsoft/moge-2-vitl-normal` | CC BY-NC-SA 4.0 (non-commercial, share-alike). The model card adds that it was trained on datasets with their own terms, some non-commercial or research-only (among them the Waymo Open Dataset), and that the weights' licence grants no rights to them |
| WiLoR weights | CC BY-NC-ND 4.0 |
| Unitree G1 description for the tracker (`unitree_description.tar.gz`, the download BeyondMimic's README links to) | `package.xml` declares BSD. Its G1 meshes are byte-identical to Unitree's own G1 description in GMR (BSD-3-Clause, Unitree Robotics; compared 2026-12-14) |
| Unitree G1 model in GMR (`assets/unitree_g1`; retargeting and the README renders) | BSD-3-Clause, Unitree Robotics |

## Data

| Data | Licence |
| --- | --- |
| Hugging Face `vibhuti16/bharatnatyam_adavus` | CC BY-NC-ND 4.0; the dataset does not state where its videos come from |
| The web dance video behind the README results | used with the permission of its dancer and channel; not distributed |

## What this means

The MIT licence covers this repository's code only. Several components are non-commercial (GENMO, GVHMR,
SMPL-X/SMPL/MANO, MoGe-2 weights, WiLoR, the dataset), one is copyleft (ultralytics AGPL-3.0), and the dataset is
no-derivatives. Outputs of the pipeline (motions, policies, videos) are made with them and from the data, so research
use is what these terms allow; check them before any other use. Handling of data and outputs:
[docs/data_policy.md](docs/data_policy.md).

## Notices for code in `patches/wbt-beta2.patch`

The patch contains lines of the tracker's files, under these notices.

whole_body_tracking (`LICENCE`):

```
Copyright (c) 2024, The Isaac Lab Project Developers.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`scripts/play.py` and `scripts/train.py` of the tracker (Isaac Lab's licence):

```
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).

All rights reserved.

SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
