# Publishing this to GitHub

Everything is committed except one README change, which is staged. Run these
in **PowerShell**, from this folder.

## 1. Clear two stale git locks

They were left by a sandboxed git process that could not delete them.

```powershell
cd C:\Users\User\g1-walking-controller
Remove-Item .git\HEAD.lock, .git\objects\maintenance.lock -Force -ErrorAction SilentlyContinue
```

## 2. Commit the staged README and rename the branch

```powershell
git commit -m "README: add RL comparison, stance force control results, and the clip retraction"
git branch -M main
```

## 3. (Optional but recommended) regenerate the two missing media files

These were referenced by the README but had never been generated. The README
no longer links the missing ones, so this is optional — but it rebuilds the
disturbance clip from current code so the caption is guaranteed accurate.

```powershell
python scripts\make_media.py
python tuning\push_study.py
git add media/
git commit -m "Regenerate disturbance media"
```

## 4. Create the repo on GitHub

Go to <https://github.com/new>:

- Name: `g1-walking-controller`
- Public or private, your choice
- **Do not** tick "Add a README file", ".gitignore", or "license" — this repo
  already has all three, and adding them creates a conflict.

## 5. Push

```powershell
git remote add origin https://github.com/YOUR-USERNAME/g1-walking-controller.git
git push -u origin main
```

## What gets published

47 files, about 13 MB. The G1 model is **not** vendored — `.gitignore`
excludes `models/unitree_g1/`, and `models/README.md` says how to fetch it.

Images in the README, all present:

| file | what it shows |
|---|---|
| `media/walk.gif` | the forward gait |
| `media/human.gif` | the `human` preset |
| `media/push_recovery.gif` | the failure case, a push past the limit |
| `rl/reward_curve_200M.png` | the learned policy converging |
| `media/stride_saturation.png` | stride capped at ~5 cm |
| `media/contact_phases.png` | contact timing |

## Not in the repo, and why

The trained RL policy weights (`g1_policy_final.pkl`, 2 MB). The Colab
session died before the browser download completed and the Drive mount had
failed, so the file was lost. The measured results survive because Colab
saved the notebook's outputs. `rl/train_g1_colab.ipynb` now downloads the
weights before anything else can crash; a rerun is ~98 minutes.
