#!/bin/bash
# Login-node cron job (every 10 min): keeps one night-50 pod alive until DONE or FAILED, then removes itself.
# A30 via gpu-class=medium WITHOUT the course workspace (A30 nodes cannot mount it); home storage.
# If the A30 pod is Pending for > 30 min, the next launch uses a 1080 Ti (logged per session).
export USER=${USER:-$(id -un)} LOGNAME=${LOGNAME:-$(id -un)}
export PATH=/usr/local/bin:/usr/bin:/bin
source /opt/launch-sh/lib/kubevars.sh
export PATH=$PATH:/opt/launch-sh/bin
N=$HOME/DSC180-Capstone/outputs/steer50
P=n50
mkdir -p $N
launch() {
  echo "$(date '+%F %T') launching $P on $1"
  echo "$1" >> $N/launch_gpu
  if [ "$1" = a30 ]; then lab="-l gpu-class=medium"; else lab=""; fi
  launch-scipy-ml.sh -g 1 -v "$1" $lab -c 8 -m 64 -B -N $P -- bash -c \
    'cd ~/DSC180-Capstone && bash steering/steer50/night50.sh >> ~/runs/night50.txt 2>&1; sleep 60' 2>&1 | grep -E 'PODNAME|ERROR|denied'
}
line=$(kubectl get pod $P --no-headers 2>&1)
if echo "$line" | grep -q -E "refused|Unable to connect|error: You must be logged in"; then echo "$(date '+%F %T') kubectl cannot reach the cluster; no action"; exit 0; fi
echo "$line" | grep -q NotFound && line=""
st=$(echo "$line" | awk '{print $3}')
echo "$(date '+%F %T') tick: pod ${st:-none}"
if [ -f $N/DONE ] || [ -f $N/FAILED ]; then
  if [ -n "$st" ] && [ "$st" != "Running" ]; then kubectl delete pod $P --wait=false; fi
  if [ -z "$st" ]; then crontab -l | grep -v relaunch50 | crontab -; echo "$(date '+%F %T') program finished; cron entry removed"; fi
  exit 0
fi
age=0
if [ -n "$st" ]; then
  created=$(kubectl get pod $P -o jsonpath='{.metadata.creationTimestamp}')
  age=$(( $(date +%s) - $(date -d "$created" +%s) ))
fi
gpu=a30
[ -f $N/use_1080ti ] && gpu=1080ti
case "$st" in
  "") launch $gpu ;;
  Running|ContainerCreating|PodInitializing) : ;;
  Pending)
    if [ $age -gt 1800 ] && [ "$gpu" = a30 ]; then
      echo "$(date '+%F %T') A30 pending ${age}s; switching to 1080ti"; touch $N/use_1080ti
      kubectl delete pod $P --wait=true; launch 1080ti
    fi ;;
  Init*)
    if [ $age -gt 900 ]; then
      echo "$(date '+%F %T') stuck initialising ${age}s: $line"; kubectl delete pod $P --wait=true; launch $gpu
    fi ;;
  *) echo "$(date '+%F %T') pod ended ($st); relaunching"; kubectl delete pod $P --wait=true; launch $gpu ;;
esac
