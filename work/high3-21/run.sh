set -euo pipefail
py=.venv/bin/python
manifest=$(cat "$dir/trained.txt")
stage() {
    local module=$1 folder=$2 record="$dir/$3.txt"
    shift 3
    if [[ ! -s "$record" ]]; then
        local since
        since=$("$py" -c 'import time; print(time.time_ns())')
        if [[ $module == evaluate ]]; then
            "$py" -u main.py --seed "$seed" --console -m "$module" --input "$manifest" "$@"
        else
            "$py" -u scripts/dual_idle.py "$module" "$manifest" "$@"
        fi
        "$py" - "$folder" "$manifest" "$since" "$record" <<'PY'
from pathlib import Path
import json, os, sys
folder, source, since, record = sys.argv[1:]
paths = (Path('data') / folder / os.environ['d']).glob('*#*/manifest.json')
result, = (p for p in paths if not p.parent.name.startswith('.') and p.stat().st_mtime_ns >= int(since)
           and any(Path(item['manifest']).resolve() == Path(source).resolve()
                   for item in json.loads(p.read_text())['dependencies']))
tmp = Path(record + '.tmp')
tmp.write_text(str(result.absolute()) + '\n')
tmp.replace(record)
PY
    fi
    manifest=$(cat "$record")
    test -f "$manifest"
    echo "$(date -Is) 配置=$key 阶段=$module 已发布=$manifest"
}

stage calibrate 6_calibrate calibrated --decision joint --group-fpr-cap 0.01 --joint-flight-cap 0.05
stage detect 7_detect detected --split test
CUDA_VISIBLE_DEVICES="" stage evaluate 8_evaluate evaluated
"$py" "$dir/compare.py" > "$dir/report.log"
touch "$dir/done"
