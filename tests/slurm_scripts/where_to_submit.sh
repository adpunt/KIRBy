#!/bin/bash
# Read-only checks. Slurm chooses the default billing association.
# --fits 8 64G reports node capacity on both clusters.
# --fits 8 64G 12:00:00 compares estimated starts for a batch request.
# --interactive 8 64G 04:00:00 prints a shell command only after a start estimate.
set -uo pipefail
U=${USER:-scat9264}
queue_helper="$(dirname "$0")/queue_ledgers.py"
if [ "${1:-}" = "--interactive" ] || { [ "${1:-}" = "--fits" ] && [ "$#" -eq 4 ]; }; then
  if [ "$#" -ne 4 ]; then
    echo "usage: $0 $1 <cores> <memory> <HH:MM:SS>" >&2
    exit 2
  fi
  args=(check --cpus "$2" --mem "$3" --time "$4")
  if [ "$1" = "--interactive" ]; then args+=(--interactive); fi
  exec python3 "$queue_helper" "${args[@]}"
fi
# Node states that cannot take new work, whatever their idle-CPU count says.
# [$] is a node inside a RESERVATION: its idle CPUs are only usable by jobs in
# that reservation, so counting them as free is what produced the phantom
# capacity above. If you are in the reservation the counts here are
# conservative, never optimistic.
UNAVAILABLE='drain|drng|down|maint|resv|fail|unk|boot|pow|[$]'

# ---------------------------------------------------------------- helpers
# Memory per core, in MB, read from the partition's own nodes. Do not assume
# 8 GB/core -- read it, because a fat node changes it.
mem_per_core_mb() {
  sinfo --clusters="$cluster" -h -N -p "$1" -o "%c %m %N" 2>/dev/null \
    | awk 'NF==3 && $3!="htc-g011" && $1+0>0 && $2+0>0 {c+=$1; m+=$2} END {printf "%d", (c>0 ? m/c : 0)}'
}

# "<fits now> <allocatable nodes> <big enough anywhere> <all nodes> <free-mem unknown>"
# for a (cores, MB) shape on one partition.
#   fits now          = idle cores AND free memory both sufficient on one node
#                       that is allocatable
#   big enough anywhere = the node's TOTAL memory is sufficient, counted over
#                       EVERY node including the drained ones, so "no node is
#                       large enough" is never confused with "every node is
#                       busy". devel reported 0/0 on 2026-09-02 because it was
#                       in maintenance, not because it was too small.
# %e is per-node free memory. Not every Slurm build fills it in; when it is
# missing capacity now is unknown and the node is left out of FITS-NOW.
nodes_that_fit() {
  sinfo --clusters="$cluster" -h -N -p "$1" -o "%N %c %m %e %t %C" 2>/dev/null \
    | awk -v rc="$2" -v rm="$3" -v bad="$UNAVAILABLE" '
        NF==6 && $1!="htc-g011" && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ {
          n_all++
          if ($2 + 0 >= rc && $3 + 0 >= rm) big_all++
          if ($5 ~ bad || $5 !~ /^(idle|mix|alloc|comp)$/) next
          n_ok++
          split($6, a, "/"); idle_c = a[2] + 0
          free_m = ($4 ~ /^[0-9]+$/) ? $4 + 0 : -1
          if (free_m < 0) { unknown = 1; next }
          if (idle_c >= rc && free_m >= rm && $3 >= rm && $2 >= rc) now++
        }
        END { printf "%d %d %d %d %d", now+0, n_ok+0, big_all+0, n_all+0, unknown+0 }'
}

to_mb() {
  local v n
  v=$(printf '%s' "$1" | tr 'a-z' 'A-Z' | tr -d ' ')
  case "$v" in
    *TB|*T) n=${v%%T*}; echo $(( n * 1024 * 1024 )) ;;
    *GB|*G) n=${v%%G*}; echo $(( n * 1024 )) ;;
    *MB|*M) n=${v%%M*}; echo "$n" ;;
    *)      echo "$v" ;;
  esac
}

# ------------------------------------------------------- --fits <cores> <mem>
# Answer, before submitting, whether a shape can be placed at all. This is the
# sentence that was missing when 12923011 was written.
if [ "${1:-}" = "--fits" ]; then
  req_c="${2:-}"; req_m_in="${3:-}"
  if [ "$#" -ne 3 ] || ! [[ "$req_c" =~ ^[1-9][0-9]*$ && "$req_m_in" =~ ^[1-9][0-9]*([MmGgTt][Bb]?)?$ ]]; then
    echo "usage: $0 --fits <cores-per-task> <memory-per-task, e.g. 256G>" >&2
    exit 2
  fi
  req_m=$(to_mb "$req_m_in")

  echo "REQUESTED   ${req_c} cores, ${req_m} MB per task"
  echo
  printf "  %-12s %-9s %-14s %-11s %-11s %s\n" \
         PART GB/CORE "MEM-FOOTPRINT" "FITS-NOW" "BIG-ENOUGH" NOTE
  for cluster in arc htc; do
    echo "$cluster"
    for P in short medium long legacy interactive devel; do
      mpc=$(mem_per_core_mb "$P")
      read -r now n_ok big n_all unknown <<<"$(nodes_that_fit "$P" "$req_c" "$req_m")"
      if [ "${n_all:-0}" -eq 0 ] || [ "${mpc:-0}" -le 0 ]; then
        printf "  %-12s %-9s %s\n" "$P" "?" "no node info for this partition"
        continue
      fi
      # What the request really costs the scheduler: the cores you asked for, or
      # the cores its memory ties up, whichever is bigger.
      equiv=$(( (req_m + mpc - 1) / mpc ))
      foot=$(( equiv > req_c ? equiv : req_c ))
      if [ "$big" -eq 0 ]; then
        note="NO NODE IS LARGE ENOUGH — this shape can never run here"
      elif [ "$n_ok" -eq 0 ]; then
        note="every node draining, reserved or in maintenance right now"
      elif [ "$now" -eq 0 ]; then
        note="large enough nodes exist, none confirmed free now"
      else
        note=""
      fi
      [ "${unknown:-0}" -eq 1 ] && note="${note:+$note; }free memory not reported, unknown nodes omitted"
      printf "  %-12s %-9s %-14s %-11s %-11s %s\n" \
             "$P" "$(( (mpc + 512) / 1024 ))" "${foot} cores" \
             "$now / $n_all" "$big / $n_all" "$note"
    done
    echo
  done
  echo "MEM-FOOTPRINT estimates the cores needed for the requested memory."
  echo "Use --fits <cores> <memory> <HH:MM:SS> for measured start times."
  exit 0
fi

# Old submit scripts parse these two formats. Neither runs a Slurm job.
if [ "${1:-}" = "--best-cluster-account" ]; then
  only="${2:-}"
  clusters="${only:-${BEST_CLUSTERS:-arc,htc}}"
  # "<cluster> <account>" per association. -P is '|'-separated, one row each.
  allowed=$(sacctmgr -n -P show assoc user="$U" format=cluster,account 2>/dev/null \
            | awk -F'|' 'NF>=2 && $1!="" && $2!="" {print $1, $2}' | sort -u)
  # The user's own row per (cluster, account). sshare -M prints one block per
  # cluster; with -P and an explicit Cluster column every row names its cluster.
  shares=$(sshare -M "$clusters" -n -P -u "$U" -o Cluster,Account,User,FairShare 2>/dev/null \
           | awk -F'|' -v u="$U" 'NF==4 && $3==u && $4 ~ /^[0-9.eE+-]+$/ {print $4, $1, $2}')
  best=$(printf '%s\n' "$shares" | while read -r fs cl acct; do
           [ -n "$acct" ] || continue
           # An association sacctmgr does not list cannot be billed; when
           # sacctmgr gave nothing at all, sshare's own rows are the list.
           if [ -z "$allowed" ] || printf '%s\n' "$allowed" | grep -qx "$cl $acct"; then
             echo "$fs $cl $acct"
           fi
         done | sort -g -r | head -1)
  [ -n "$best" ] || { echo "where_to_submit --best-cluster-account: no FairShare row for $U on ${clusters}" >&2; exit 1; }
  echo "$best" | awk '{print $2, $3}'
  exit 0
fi

if [ "${1:-}" = "--emit" ]; then
  allowed=$(sacctmgr -n show assoc user="$U" format=account%40 2>/dev/null | awk 'NF{print $1}' | sort -u)
  acct=$(sshare -n -u "$U" -o Account,FairShare 2>/dev/null \
    | awk 'NF>=2 {print $2, $1}' \
    | while read -r fs a; do printf '%s\n' "$allowed" | grep -qx "$a" && echo "$fs $a"; done \
    | sort -rn | head -1 | awk '{print $2}')
  part="${EMIT_PARTITION:-medium}"
  [ -n "$acct" ] || { echo "where_to_submit --emit: could not determine account" >&2; exit 1; }
  echo "$acct $part"
  exit 0
fi

if [ "$#" -ne 0 ]; then
  echo "usage: $0 [--fits cores memory [HH:MM:SS] | --interactive cores memory HH:MM:SS]" >&2
  exit 2
fi
echo "Allowed associations and fair share"
sacctmgr -n show assoc user="$U" format=cluster,account%20,partition%12,qos%30
sshare -M arc,htc -u "$U" -o Cluster,Account,User,FairShare
for cluster in arc htc; do
  echo "$cluster partition limits and CPU counts"
  sinfo --clusters="$cluster" -o "%.12P %.6a %.12l %.6t %C"
  echo "$cluster jobs by partition, state, reason, wall and memory"
  squeue --clusters="$cluster" -h -u "$U" -o "%P|%T|%r|%l|%m" | sort | uniq -c
  echo "$cluster running jobs by time left"
  squeue --clusters="$cluster" -h -u "$U" -t RUNNING -o "%L|%i|%P|%b" | sort
  echo "$cluster pending jobs across users by partition"
  squeue --clusters="$cluster" -h -t PENDING -o "%P" | sort | uniq -c | sort -rn
done
bash "$0" --fits 8 64G
echo "Ledger jobs"
python3 "$queue_helper" check || exit 1
echo "Interactive sessions"
python3 "$queue_helper" check --interactive --cpus 8 --mem 32G --time 04:00:00
