# Nucleotide searches on random draws of 5,000 and 10,000 rows

Her request, 2026-12-03: "try out 5k and 10k and compare to the full set of results".
One block = one interactive session. Get the shell first, wait for the prompt, then type the
lines. A session ends at 4 hours; start a new one and run the same line again: configurations
already scored are read back from the result store, not refitted.

Shell:
```
srun --clusters=htc --account=stat-cadd -p interactive --cpus-per-task=8 --mem=64G --time=04:00:00 --pty /bin/bash
```
Inside every session, first:
```
cd /data/stat-ecr/scat9264/KIRBy
git pull
export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
mkdir -p /data/stat-ecr/scat9264/subset_logs
```

## nt_H3K27me3, 5000 rows
```
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 0 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_5000_f0.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 1 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_5000_f1.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 2 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_5000_f2.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 3 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_5000_f3.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 4 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_5000_f4.log
```

## nt_H3K9me3, 5000 rows
```
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 0 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_5000_f0.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 1 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_5000_f1.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 2 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_5000_f2.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 3 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_5000_f3.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 4 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_5000_f4.log
```

## gb_human_enhancers_cohn, 5000 rows
```
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 0 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_5000_f0.log
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 1 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_5000_f1.log
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 2 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_5000_f2.log
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 3 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_5000_f3.log
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 4 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_5000_f4.log
```

## nt_H3K9ac, 5000 rows
```
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 0 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_5000_f0.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 1 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_5000_f1.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 2 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_5000_f2.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 3 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_5000_f3.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 4 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_5000_f4.log
```

## nt_H3K4me3, 5000 rows
```
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 0 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_5000_f0.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 1 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_5000_f1.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 2 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_5000_f2.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 3 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_5000_f3.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 4 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_5000_f4.log
```

## nt_promoter_tata, 5000 rows
```
python -u tests/experiments/orchestrate/search_unit.py nt_promoter_tata --fold 0 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_promoter_tata_5000_f0.log
python -u tests/experiments/orchestrate/search_unit.py nt_promoter_tata --fold 1 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_promoter_tata_5000_f1.log
python -u tests/experiments/orchestrate/search_unit.py nt_promoter_tata --fold 2 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_promoter_tata_5000_f2.log
python -u tests/experiments/orchestrate/search_unit.py nt_promoter_tata --fold 3 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_promoter_tata_5000_f3.log
python -u tests/experiments/orchestrate/search_unit.py nt_promoter_tata --fold 4 --n-sequences 5000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_promoter_tata_5000_f4.log
```

## nt_H3K27me3, 10000 rows
```
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 0 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_10000_f0.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 1 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_10000_f1.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 2 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_10000_f2.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 3 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_10000_f3.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K27me3 --fold 4 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K27me3_10000_f4.log
```

## nt_H3K9me3, 10000 rows
```
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 0 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_10000_f0.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 1 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_10000_f1.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 2 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_10000_f2.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 3 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_10000_f3.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9me3 --fold 4 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9me3_10000_f4.log
```

## gb_human_enhancers_cohn, 10000 rows
```
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 0 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_10000_f0.log
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 1 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_10000_f1.log
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 2 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_10000_f2.log
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 3 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_10000_f3.log
python -u tests/experiments/orchestrate/search_unit.py gb_human_enhancers_cohn --fold 4 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/gb_human_enhancers_cohn_10000_f4.log
```

## nt_H3K9ac, 10000 rows
```
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 0 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_10000_f0.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 1 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_10000_f1.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 2 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_10000_f2.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 3 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_10000_f3.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K9ac --fold 4 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K9ac_10000_f4.log
```

## nt_H3K4me3, 10000 rows
```
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 0 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_10000_f0.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 1 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_10000_f1.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 2 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_10000_f2.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 3 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_10000_f3.log
python -u tests/experiments/orchestrate/search_unit.py nt_H3K4me3 --fold 4 --n-sequences 10000 2>&1 | tee -a /data/stat-ecr/scat9264/subset_logs/nt_H3K4me3_10000_f4.log
```

nt_promoter_tata has 5,274 rows, so it has no 10,000-row block.

## Comparison, on the login node once the searches are done (reads only)
```
cd /data/stat-ecr/scat9264/KIRBy && python3 tests/experiments/orchestrate/subset_size_seconds_and_scores.py nt_H3K27me3 nt_H3K9me3 gb_human_enhancers_cohn nt_H3K9ac nt_H3K4me3 nt_promoter_tata
```
