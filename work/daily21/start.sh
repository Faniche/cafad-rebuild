set -eu
cd "$Y"
exec 9>work/daily21/queue.lock
flock -n 9
export nproc=36 data_proc_usage=100% PYTHONPATH="$Y" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 seed=42 CUDA_VISIBLE_DEVICES=0,1,3
export ref="$Y/work/high3-21" original="$Y/work/tune20/32_4_0.0002_0.25_0.5_256_6_16/flight"
for i in {22..27};do
 export W="$Y/work/daily21/m$i" d="adsbrawdata_05${i}_repair_labels_first_ms"
 mkdir -p "$W"
 test ! -f "$W/decouple.csv" || continue
 export TMPDIR="$R/data/tmp/$(basename "$Y")/daily21/m$i"
 mkdir -p "$TMPDIR"
 for folder in 0_preprocess 1_split 2_segment;do
 mkdir -p "data/$folder/$d"
 for src in "$B/data/$folder/$d"/*;do
 dst="data/$folder/$d/$(basename "$src")"
 test -f "$src/manifest.json" || continue
 if ! test -e "$dst";then ln -s "$(realpath "$src")" "$dst";fi
 test "$dst" -ef "$src"
 done
 done
 export S="$Y/data/2_segment/$d/$(basename "$(dirname "$(cat "$P/m$i/2_segment.txt")")")/manifest.json"
 export I="$Y/data/4_inject/$d/observed-high3-$i"
 echo "$(date -Is) $W $S"
 cp "$ref"/{compare.py,decouple.py,run.sh} "$W/"
 if ! test -s "$W/group.txt";then
 .venv/bin/python work/daily21/group.py --seed 42 --console -m group --input "$S" --min-group-members 3500 --min-reference-flights 200 --merge-target-members 45000 --merge-target-reference-flights 400 > "$W/group.log" 2>&1
 ls -t "$Y/data/3_group/$d/"*#42/manifest.json |head -1 >"$W/group.txt"
 fi
 export G=$(cat "$W/group.txt")
 if ! test -f "$I/manifest.json";then
 mkdir -p "$I/data"
 src="$(dirname "$(cat "$P/m$i/ready")")/data/observations.parquet"
 test -e "$I/data/observations.parquet" || ln "$src" "$I/data/observations.parquet"
 test "$src" -ef "$I/data/observations.parquet"
 .venv/bin/python "$ref/observed_labels.py" labels "$G" "$I" --log "$W/labels.log" >"$W/labels.out" 2>&1
 fi
 if ! test -e "$W/done";then .venv/bin/python -u work/daily21/train.py >"$W/train.log" 2>&1;fi
 .venv/bin/python "$W/decouple.py" >"$W/decouple.log"
 echo "$(date -Is) finished $d"
done
