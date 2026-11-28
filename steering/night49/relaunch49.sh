#!/bin/bash
# Login-node cron job (every 10 min): keeps one night-49 pod alive until DONE and elig/DONE (or FAILED), then removes itself.
# GPU: 1080ti (amended Nov 28 07:05; the course is limited to gpu-class=small and the only small A30, n57, is disabled). A pending pod waits in the queue; a pod stuck initialising (mount failure) > 15 min is relaunched.
export USER=${USER:-$(id -un)} LOGNAME=${LOGNAME:-$(id -un)}   # cron sets neither; kubevars.sh needs USER
export PATH=/usr/local/bin:/usr/bin:/bin
source /opt/launch-sh/lib/kubevars.sh
export PATH=$PATH:/opt/launch-sh/bin
W=/dsmlp/workspaces-fs05/DSC180A_FA26_001/home/yuz271
N=$W/DSC180-Capstone/outputs/night49
P=n49
mkdir -p $N
GPU=1080ti
launch() {
  echo "$(date '+%F %T') launching $P on $1"
  echo "$1" > $N/launch_gpu
  launch-scipy-ml.sh -W DSC180A_FA26_001 -g 1 -v "$1" -c 8 -m 64 -B -N $P -- bash -c \
    'cd ~/DSC180-Capstone && bash steering/night49/night49.sh >> ~/runs/night49.txt 2>&1; sleep 60' 2>&1 | grep -E 'PODNAME|ERROR|denied'
}
line=$(kubectl get pod $P --no-headers 2>&1)
if echo "$line" | grep -q -E "refused|Unable to connect|error: You must be logged in"; then echo "$(date '+%F %T') kubectl cannot reach the cluster; no action"; exit 0; fi
echo "$line" | grep -q NotFound && line=""
st=$(echo "$line" | awk '{print $3}')
echo "$(date '+%F %T') tick: pod ${st:-none}"
if { [ -f $N/DONE ] && [ -f $N/elig/DONE ]; } || [ -f $N/FAILED ]; then
  if [ -n "$st" ] && [ "$st" != "Running" ]; then kubectl delete pod $P --wait=false; fi
  if [ -z "$st" ]; then crontab -l | grep -v relaunch49 | crontab -; echo "$(date '+%F %T') program finished; cron entry removed"; fi
  exit 0
fi
age=0
if [ -n "$st" ]; then
  created=$(kubectl get pod $P -o jsonpath='{.metadata.creationTimestamp}')
  age=$(( $(date +%s) - $(date -d "$created" +%s) ))
fi
case "$st" in
  "") launch $GPU ;;
  Running|ContainerCreating|PodInitializing) : ;;
  Pending) : ;;                                   # wait in the queue
  Init*)
    if [ $age -gt 900 ]; then
      echo "$(date '+%F %T') stuck initialising ${age}s: $line"; kubectl delete pod $P --wait=true; launch $GPU
    fi ;;
  *) echo "$(date '+%F %T') pod ended ($st); relaunching"; kubectl delete pod $P --wait=true; launch $GPU ;;
esac
