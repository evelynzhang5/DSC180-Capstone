# Running on DSMLP

- Login: `ssh -i ~/.ssh/id_ed25519_dsmlp <user>@dsmlp-login.ucsd.edu` (Duo push).
- Workspace path on the login node: `/dsmlp/workspaces-fs05/DSC180A_FA26_001/home/<user>/`. Inside a pod the same
  folder is `$HOME`, so pod scripts must use `$HOME/...` paths.
- Sync code from a laptop: `rsync -az -e "ssh -i ~/.ssh/id_ed25519_dsmlp" <folder> <user>@dsmlp-login.ucsd.edu:<workspace>/DSC180-Capstone/`.

## Launch a background GPU pod

```bash
source /opt/launch-sh/lib/kubevars.sh
launch-scipy-ml.sh -W DSC180A_FA26_001 -g 1 -c 8 -m 32 -B -N <pod-name> -- bash -c '<command>'
```

- Pass the command base64-encoded (`echo $B64 | base64 -d | bash`) to avoid quoting problems.
- Inside it: `cd $HOME/DSC180-Capstone`, `exec > >(tee $HOME/runs/<name>-$(date +%Y%m%d-%H%M%S).txt) 2>&1`, run with
  `SMOKE=1` first, check the smoke outputs, then the full run, then `echo "##### ALL DONE"`.
- Logs: `$HOME/runs/`. Pod status: `kubectl get pods`. Clean up: `kubectl delete pod <pod-name>` (source kubevars.sh
  first). GPUs vary (GTX 1080 Ti or A30), and queue waits can reach a few hours.

## A30 pods (used from night 50 on)

- The course's pods default to `gpu-class=small`; the only small-class A30 has been disabled since Nov 26, 2026, so
  small-class pods land on a GTX 1080 Ti (11 GB) or wait.
- An A30 is available with `-l gpu-class=medium`, but those nodes **cannot mount the course workspace**, so run from
  home storage (quota ≈ 10 GB) and omit `-W`:
  `bash -lc "launch-scipy-ml.sh -g 1 -v a30 -l gpu-class=medium -c 8 -m 64 -B -N <name> -- bash -c \"cd ~/DSC180-Capstone && bash <launcher>.sh >> ~/runs/<name>.txt 2>&1; sleep 30\""`
  (`bash -lc` is needed from a non-login ssh shell).
- Pods are limited to 6 hours; long runs used a login-node cron job to relaunch and resume (`relaunch49.sh`,
  `relaunch50.sh`). Delete finished pods: they hold the GPU quota.

## Conventions we used

- Every experiment, including smoke tests, runs on a pod. Locally: syntax checks, CPU dry runs, analysis of pulled
  outputs.
- The design and decision rule are frozen and committed before the run. Outputs stay in `outputs/` (not in git);
  small result files are copied into the repo.
