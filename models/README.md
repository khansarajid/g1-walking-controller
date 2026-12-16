# Robot model

This repo does not vendor the G1 model. Fetch it from **MuJoCo Menagerie**:

```bash
git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie && git sparse-checkout set unitree_g1 && cd ..
cp -r mujoco_menagerie/unitree_g1 models/
```

The code looks for `models/unitree_g1/scene.xml` and a few other common
locations automatically; otherwise pass `--model /path/to/scene.xml`.

**Model used:** `unitree_g1`, the 29-DoF variant (6 per leg, 3 waist, 7 per
arm). 33.3 kg, 0.79 m pelvis height standing.

**Licence:** the Menagerie G1 model is distributed under the BSD-3-Clause
licence by Unitree Robotics. See the `LICENSE` file inside the `unitree_g1`
folder you download, and keep it alongside the model if you redistribute it.
MuJoCo Menagerie itself is Apache-2.0.
