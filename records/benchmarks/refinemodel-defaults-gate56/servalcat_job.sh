#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
# The Servalcat arm of record e4-servalcat-matched-geometry, run once (CPU) on the inputs of the gate56 sv stage
# (STUDY: the same list.json, half maps and E4 starts as the Celeris arm), scored by the same scorer.
#   servalcat_job.sh STUDY   (environment: SERVALCAT, CLIBD_MON = CCP4 7.1 monomer library, PHENIX = Phenix 2.1-6048,
#   PY = the Celeris Python, CODE = the Celeris checkout at STUDY/COMMIT)
#   per case (the 16 E4 half-map cases, primary start) and arm: servalcat refine_spa_norefmac --map <half map 1>
#   --model <start> -d <d> --monlib <CCP4 7.1 monomers> -o m [extra], ten cycles (default), two threads per run;
#   arms: default (its own weight) and --weight w --no_weight_adjust for w in 0.00001 0.002 0.02 0.06 0.2 0.45 0.8.
#   Models -> STUDY/out/servalcat_<arm>/<case>.pdb + run record .json (rc, seconds, command, version, weight used per
#   cycle read from sv.log), then Phenix 2.1-6048 scoring (scripts/modelrefine_heldout.py score at STUDY/COMMIT, as
#   the Celeris arm) -> STUDY/out/scores/servalcat_<arm>__<case>.json.
set -o pipefail
S=${1:?STUDY}; SV=${SERVALCAT:?}; : ${CLIBD_MON:?} ${PHENIX:?} ${PY:?} ${CODE:?}
export PYTHONPATH=$CODE:$CODE/scripts CELERIS_DEVICE=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 CELERIS_ACCEPT_LICENSE=1 \
       CELERIS_CONFIG_DIR=$S/config_servalcat
mkdir -p $CELERIS_CONFIG_DIR $S/logs; cd $S
exec > >(tee -a $S/logs/servalcat_${LSB_JOBID:-local}.log) 2>&1
echo "$(date '+%F %T') job ${LSB_JOBID:-none} host $(hostname -s) cpus $(nproc) servalcat $($SV --version 2>&1 | head -1)"
CASES="9rhe_half1_af 21fj_half1_af 32qb_half1_af 32zb_half1_af 9wdw_half1_p1.0 9vna_half1_af 24nd_half1_af 9wq7_half1_af 9rmk_half1_af 9tcc_half1_p1.0 37xd_half1_af 9xa3_half1_p1.0 9q0m_half1_af 9ypf_half1_af 9u4o_half1_af 9kof_half1_af"
ARMS="default w0.00001 w0.002 w0.02 w0.06 w0.2 w0.45 w0.8"
one() {
  arm=$1; c=$2; pid=${c%%_*}; st=${c#*_half1_}
  read emd res < <($PY -c "import json;e=next(e for e in json.load(open('list.json'))['entries'] if e['pdb']=='$pid');print(e['emd'], e['res'])")
  extra=""; [ $arm != default ] && extra="--weight ${arm#w} --no_weight_adjust"
  O=$S/out/servalcat_$arm; w=$O/work_$c; [ -f $O/$c.json ] && return 0
  mkdir -p $w; cd $w; t0=$(date +%s)
  $SV refine_spa_norefmac --map $S/data/emd_${emd}_half_map_1.map --model $S/out/starts/${pid}_$st.pdb -d $res --monlib $CLIBD_MON -o m $extra > sv.log 2>&1; rc=$?
  t=$(( $(date +%s) - t0 )); [ -f m.pdb ] && cp m.pdb $O/$c.pdb
  $PY - $O/$c.json $rc $t "$extra" $res <<'PY'
import json, re, sys
out, rc, t, extra, res = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
log = open(out.replace(".json", "").rsplit("/", 1)[0] + "/work_" + out.rsplit("/", 1)[1][:-5] + "/sv.log").read()
ver = re.search(r"# Servalcat ver\. (\S+)", log)
json.dump(dict(rc=rc, seconds=t, program="servalcat", version=ver.group(1) if ver else None,
               cmd=f"servalcat refine_spa_norefmac --map <half map 1> --model <start> -d {res} --monlib <CCP4 7.1 monomers> -o m {extra}".strip(),
               weight_auto=[float(x) for x in re.findall(r"Will use weight=\s*([0-9.eE+-]+)", log)],
               weight_per_cycle=[float(x) for x in re.findall(r"(?m)^\s*weight = ([0-9.eE+-]+)", log)],
               cycles=len(re.findall(r"(?m)^=+ CYCLE", log)) or None), open(out, "w"), indent=1)
PY
  echo "$arm $c rc $rc $t s"
}
export -f one; export S PY SV CLIBD_MON
for a in $ARMS; do for c in $CASES; do echo "$a $c"; done; done | xargs -P ${NPAR:-8} -n 2 bash -c 'one "$0" "$1"'
echo "$(date '+%F %T') servalcat runs done: $(ls out/servalcat_*/*.pdb | wc -l) models"
for a in $ARMS; do for c in $CASES; do [ -f out/servalcat_$a/$c.pdb ] && [ ! -f out/scores/servalcat_${a}__$c.json ] && echo servalcat_$a/$c; done; done \
  | xargs -r -P ${NPAR:-8} -n 1 $PY $CODE/scripts/modelrefine_heldout.py score --list list.json --data data --out out --nproc 2 >> $S/logs/servalcat_score.log 2>&1
echo "$(date '+%F %T') scored: $(ls out/scores/servalcat_*__*.json 2>/dev/null | wc -l)"
echo "FLATB_SERVALCAT_DONE $(date '+%F %T')"
