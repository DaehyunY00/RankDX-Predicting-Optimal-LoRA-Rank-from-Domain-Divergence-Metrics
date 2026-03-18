# RankDX Todo List

## Current Status

- `README`의 Phase 1 `Step 1 → Step 2 → Step 3` 산출물은 확인됨
  - `results/divergence/cpu_metrics_partial.json` 존재
  - `results/divergence/gpu_metrics_partial.json` 존재
  - `results/divergence/divergence_matrix.json` 존재
- `divergence_matrix.json`에는 5개 도메인(`medical`, `legal`, `code`, `finance`, `science`)이 모두 있고, 각 도메인에 핵심 5개 지표가 모두 존재함
  - `ppl_gap`
  - `js_divergence`
  - `vocab_distance`
  - `embedding_distance`
  - `probe_distance`
- 구현 검증
  - `pytest -m 'not slow' -q` 통과
  - `python -m compileall rankdx scripts` 통과
- 아직 없는 것
  - `results/experiment_log.csv` 없음
  - 즉, Phase 2의 60-run 실험 로그가 없어서 Phase 3 분석을 “실제 데이터로” 끝까지 실행한 상태는 아님

## 1. Local Sanity Check

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
pytest -m 'not slow' -q
python -m compileall rankdx scripts
```

## 2. Verify Phase 1 Outputs Again

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
python - <<'PY'
import json
from pathlib import Path

p = Path("results/divergence/divergence_matrix.json")
data = json.loads(p.read_text())
domains = data["domains"]
required = ["ppl_gap", "js_divergence", "vocab_distance", "embedding_distance", "probe_distance"]

print("domains:", list(domains.keys()))
for domain, record in domains.items():
    missing = [key for key in required if key not in record or record[key] is None]
    print(domain, "OK" if not missing else f"MISSING: {missing}")
PY
```

## 3. If You Want To Re-run Phase 1 From Scratch On Local M4

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
python scripts/run_cpu_divergence.py
python scripts/run_gpu_divergence.py
python scripts/build_divergence_matrix.py
```

## 4. Check Whether Phase 2 Log Exists

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
test -f results/experiment_log.csv && echo "experiment_log.csv exists" || echo "experiment_log.csv is missing"
```

## 5. If Phase 2 Has Not Started Yet

- Open `notebooks/colab_runner.ipynb` in Colab
- Run Cell 1 → Cell 5 repeatedly until all `(model, domain, rank)` runs are completed

Colab notebook itself already handles:

- dependency install
- Drive artifact path setup
- training metadata save
- baseline cache reuse
- pending exact code evaluation resume
- experiment logging

## 6. Progress Check After Each Colab Session

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
python - <<'PY'
from pathlib import Path
import pandas as pd

log_path = Path("results/experiment_log.csv")
if not log_path.exists():
    print("experiment_log.csv is missing")
else:
    df = pd.read_csv(log_path)
    completed = df[df["status"].fillna("completed") == "completed"]
    print("rows:", len(df))
    print("completed:", len(completed))
    print(completed[["run_id", "domain", "rank", "domain_acc"]].tail(10).to_string(index=False))
PY
```

## 7. Check Pending Exact Code Evaluations

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
ls -la results/pending_code_eval
```

If there are pending files, resume them in Colab through the notebook Cell 5 logic before final analysis.

## 8. Start Phase 3 Only After Phase 2 Is Complete

Expected condition:

- `results/experiment_log.csv` exists
- completed rows are close to or equal to 60
- `results/pending_code_eval/` is empty

Quick check:

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
python - <<'PY'
from pathlib import Path
import pandas as pd

log_path = Path("results/experiment_log.csv")
pending_dir = Path("results/pending_code_eval")

if not log_path.exists():
    print("FAIL: experiment_log.csv missing")
else:
    df = pd.read_csv(log_path)
    completed = df[df["status"].fillna("completed") == "completed"]
    print("completed rows:", len(completed))
    print("pending code eval files:", len(list(pending_dir.glob("*.json"))))
PY
```

## 9. Run Phase 3 Analysis

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
python -m rankdx.analysis
```

## 10. Generate Figures

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
python -m rankdx.visualize
```

## 11. Final Output Check

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
ls -la results
ls -la results/divergence
ls -la results/figures
```

## 12. Recommended Practical Order

```bash
cd "/Users/daehyunyoo/Library/CloudStorage/GoogleDrive-dhyoo970111@gmail.com/내 드라이브/rankdx"
pytest -m 'not slow' -q
python -m compileall rankdx scripts
python scripts/build_divergence_matrix.py
test -f results/experiment_log.csv && echo "Phase 2 started" || echo "Open Colab notebook next"
```

Then:

1. Colab에서 `notebooks/colab_runner.ipynb` 실행
2. `results/experiment_log.csv`가 충분히 쌓일 때까지 반복
3. pending exact code eval이 0개인지 확인
4. `python -m rankdx.analysis`
5. `python -m rankdx.visualize`
