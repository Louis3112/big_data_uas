import os
import time
import random
import shutil
import duckdb
import lancedb
import lance
import matplotlib.pyplot as plt

# =====================================================================
# FILE CONFIGURATION & SUBSET PARAMETERS (Scale 1/100)
# =====================================================================
CSV_DIR = "dataset_open_images"
SUBSET_DIR = "dataset_subset_processed"

BBOX_CSV = os.path.join(CSV_DIR, "oidv6-train-annotations-bbox.csv")
CLASSES_CSV = os.path.join(CSV_DIR, "class-descriptions-boxable.csv")

DUCKDB_SUBSET_PATH = os.path.join(SUBSET_DIR, "open_images_subset.duckdb")
PARQUET_SUBSET_PATH = os.path.join(SUBSET_DIR, "open_images_subset.parquet")
LANCEDB_SUBSET_PATH = os.path.join(SUBSET_DIR, "open_images_subset_lance")
TEMP_DIR = os.path.join(SUBSET_DIR, ".duckdb_temp")

# Target subset: ~17,430 unique images (~1% of the 1,743,042 full train set)
SUBSET_IMAGE_LIMIT = 17430
ITERATIONS = 3
NUM_SAMPLES = 500

os.makedirs(SUBSET_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

print("=" * 75)
print(f"STAGE 1: SUBSET EXTRACTION & TRANSFORMATION ({SUBSET_IMAGE_LIMIT:,} UNIQUE IMAGES)")
print("=" * 75)

start_transform = time.perf_counter()
con = duckdb.connect(DUCKDB_SUBSET_PATH)

con.execute("SET memory_limit = '6GB';")
con.execute(f"SET temp_directory = '{TEMP_DIR}';")
con.execute("SET preserve_insertion_order = false;")
con.execute("PRAGMA threads = 4;")

# 1. Load object class descriptions
class_rows = []
with open(CLASSES_CSV, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",", 1)
        if len(parts) == 2:
            class_rows.append((parts[0].strip().strip('"'), parts[1].strip().strip('"')))

con.execute("CREATE OR REPLACE TABLE class_labels (label_code VARCHAR, class_name VARCHAR);")
con.executemany("INSERT INTO class_labels VALUES (?, ?);", class_rows)
print(f"[OK] Class dictionary loaded: {len(class_rows)} object categories")

# 2. Extract initial CSV slice and aggregate into nested structure up to 17,430 unique ImageIDs
transform_subset_sql = f"""
CREATE OR REPLACE TABLE image_metadata AS
WITH raw_boxes AS (
    SELECT
        b.ImageID,
        COALESCE(c.class_name, b.LabelName) AS class_name,
        b.LabelName AS label_code,
        b.Confidence::FLOAT AS confidence,
        [b.XMin::FLOAT, b.XMax::FLOAT, b.YMin::FLOAT, b.YMax::FLOAT] AS bbox,
        (b.IsOccluded = 1) AS is_occluded
    FROM (
        SELECT * FROM read_csv(
            '{BBOX_CSV}',
            header = true,
            delim = ',',
            strict_mode = false,
            ignore_errors = true,
            parallel = true
        )
        LIMIT 300000
    ) AS b
    LEFT JOIN class_labels AS c
        ON b.LabelName = c.label_code
)
SELECT 
    ImageID,
    COUNT(*)::INT AS total_objects,
    LIST(DISTINCT class_name) AS unique_classes,
    LIST(
        STRUCT_PACK(
            class_name := class_name,
            label_code := label_code,
            confidence := confidence,
            bbox := bbox,
            is_occluded := is_occluded
        )
    ) AS annotations
FROM raw_boxes
GROUP BY ImageID
LIMIT {SUBSET_IMAGE_LIMIT};
"""

con.execute(transform_subset_sql)
time_ingest_duck = time.perf_counter() - start_transform

total_subset_images = con.execute("SELECT COUNT(*) FROM image_metadata;").fetchone()[0]
total_subset_boxes = con.execute("SELECT SUM(total_objects) FROM image_metadata;").fetchone()[0]
print(f"[OK] DuckDB subset completed: {total_subset_images:,} images ({total_subset_boxes:,} objects)")
print(f" -> DuckDB Ingestion Time : {time_ingest_duck:.2f} seconds")

# 3. Export to Apache Parquet (Baseline Subset)
start_parquet = time.perf_counter()
con.execute(f"""
    COPY image_metadata TO '{PARQUET_SUBSET_PATH}' 
    (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 122880);
""")
time_ingest_parquet = time.perf_counter() - start_parquet
print(f" -> Parquet Export Time  : {time_ingest_parquet:.2f} seconds")

# 4. Ingest into LanceDB via Arrow Streaming Reader
start_lance = time.perf_counter()
reader = con.sql("SELECT * FROM image_metadata;").to_arrow_reader(batch_size=50000)
db_lance = lancedb.connect(LANCEDB_SUBSET_PATH)
tbl_lance = db_lance.create_table("image_metadata", data=reader, mode="overwrite")
time_ingest_lance = time.perf_counter() - start_lance
print(f" -> LanceDB Ingestion Time: {time_ingest_lance:.2f} seconds\n")

con.close()
shutil.rmtree(TEMP_DIR, ignore_errors=True)

# =====================================================================
# STAGE 2: SUBSET BENCHMARK EXECUTION (SCALE 1x)
# =====================================================================
print("=" * 75)
print(f"STAGE 2: EXECUTING SUBSET BENCHMARK ({total_subset_images:,} IMAGES)")
print("=" * 75)

con_duck = duckdb.connect(DUCKDB_SUBSET_PATH, read_only=True)
con_duck.execute("SET memory_limit = '6GB';")
con_duck.execute("PRAGMA threads = 4;")

lance_ds_path = os.path.join(LANCEDB_SUBSET_PATH, "image_metadata.lance")
lance_dataset = lance.dataset(lance_ds_path)

# Build BTree Scalar Index in LanceDB to match full-scale benchmark configuration
try:
    tbl_lance.create_scalar_index("ImageID", index_type="BTREE", replace=True)
    print("[OK] LanceDB BTree Scalar Index activated on ImageID")
except Exception as e:
    print(f"[INFO] Skipping scalar index creation: {e}")

# Sample 500 random ImageIDs and row indices
actual_samples = min(NUM_SAMPLES, total_subset_images)
sampled_rows = con_duck.execute(f"""
    SELECT ImageID FROM image_metadata
    ORDER BY hash(ImageID)
    LIMIT {actual_samples};
""").fetchall()
sampled_ids = [r[0] for r in sampled_rows]
id_list_sql = ",".join(f"'{i}'" for i in sampled_ids)

random.seed(42)
sampled_indices = random.sample(range(total_subset_images), actual_samples)
idx_list_sql = ",".join(str(i) for i in sampled_indices)

def measure_latency(func, runs=ITERATIONS):
    func()  # 1x Warm-up run
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        func()
        times.append((time.perf_counter() - t0) * 1000)
    return sum(times) / len(times)

# TEST 1: Heavy OLAP Aggregation (Unnest & Group By)
olap_sql_template = """
SELECT 
    b.class_name,
    COUNT(*) AS total_boxes,
    AVG(b.confidence) AS avg_conf,
    AVG((b.bbox[2] - b.bbox[1]) * (b.bbox[4] - b.bbox[3])) AS avg_box_area
FROM {source_table}, UNNEST(annotations) AS t(b)
WHERE b.class_name IN ('Car', 'Person', 'Tree', 'Clothing', 'Building')
GROUP BY b.class_name
ORDER BY total_boxes DESC;
"""

time_olap_duck = measure_latency(
    lambda: con_duck.execute(olap_sql_template.format(source_table="image_metadata")).fetchall()
)
time_olap_parquet = measure_latency(
    lambda: con_duck.execute(olap_sql_template.format(source_table=f"read_parquet('{PARQUET_SUBSET_PATH}')")).fetchall()
)
time_olap_lance = measure_latency(
    lambda: con_duck.execute(olap_sql_template.format(source_table="lance_dataset")).fetchall()
)

# TEST 2: Point Lookup by String ID (500 Samples)
time_id_duck = measure_latency(
    lambda: con_duck.execute(f"SELECT * FROM image_metadata WHERE ImageID IN ({id_list_sql});").fetchall()
)
time_id_parquet = measure_latency(
    lambda: con_duck.execute(f"SELECT * FROM read_parquet('{PARQUET_SUBSET_PATH}') WHERE ImageID IN ({id_list_sql});").fetchall()
)
time_id_lance = measure_latency(
    lambda: tbl_lance.search().where(f"ImageID IN ({id_list_sql})").limit(actual_samples).to_arrow()
)

# TEST 3: Random Row Offset Access (500 Samples)
time_idx_duck = measure_latency(
    lambda: con_duck.execute(f"SELECT * FROM image_metadata WHERE rowid IN ({idx_list_sql});").fetchall()
)
time_idx_parquet = measure_latency(
    lambda: con_duck.execute(f"""
        SELECT * FROM read_parquet('{PARQUET_SUBSET_PATH}', file_row_number=true) 
        WHERE file_row_number IN ({idx_list_sql});
    """).fetchall()
)
time_idx_lance = measure_latency(
    lambda: lance_dataset.take(sampled_indices)
)

# TEST 4: Disk Storage Footprint (MB)
def get_mb(p):
    if not os.path.exists(p): return 0.0
    if os.path.isfile(p): return os.path.getsize(p) / (1024 * 1024)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs) / (1024 * 1024)

mb_parquet = get_mb(PARQUET_SUBSET_PATH)
mb_duck = get_mb(DUCKDB_SUBSET_PATH)
mb_lance = get_mb(LANCEDB_SUBSET_PATH)

print("\n" + "=" * 75)
print(f"SUBSET EVALUATION SUMMARY (SCALE 1x: {total_subset_images:,} IMAGES / {total_subset_boxes:,} OBJECTS)")
print("=" * 75)
print(f"{'Evaluation Metrics':<36} | {'Parquet':<11} | {'DuckDB':<11} | {'LanceDB':<11}")
print("-" * 75)
print(f"{'0. Ingestion / Export Time (s)':<36} | {time_ingest_parquet:<11.2f} | {time_ingest_duck:<11.2f} | {time_ingest_lance:<11.2f}")
print(f"{'1. Disk Storage Size (MB)':<36} | {mb_parquet:<11.2f} | {mb_duck:<11.2f} | {mb_lance:<11.2f}")
print(f"{'2. Heavy OLAP Aggregation (ms)':<36} | {time_olap_parquet:<11.2f} | {time_olap_duck:<11.2f} | {time_olap_lance:<11.2f}")
print(f"{'3. Point Lookup by ImageID (ms)':<36} | {time_id_parquet:<11.2f} | {time_id_duck:<11.2f} | {time_id_lance:<11.2f}")
print(f"{'4. Random Access by Row Offset (ms)':<36} | {time_idx_parquet:<11.2f} | {time_idx_duck:<11.2f} | {time_idx_lance:<11.2f}")
print("=" * 75)

con_duck.close()

# =====================================================================
# STAGE 3: GENERATE 4-PANEL CHART (2x2 GRID) VIA MATPLOTLIB
# =====================================================================
technologies = ["Parquet", "DuckDB", "LanceDB"]
colors = ["#3468C0", "#E87A5D", "#2E9F75"]

metrics_config = [
    (
        "1. Disk Storage Size (MB)\n[Lower = Better Space Efficiency]",
        [mb_parquet, mb_duck, mb_lance],
        "Disk Size (MB)",
        "MB"
    ),
    (
        "2. Heavy OLAP Aggregation (ms)\n[Lower = Faster Execution]",
        [time_olap_parquet, time_olap_duck, time_olap_lance],
        "Average Latency (ms)",
        "ms"
    ),
    (
        f"3. Point Lookup by ImageID - {actual_samples} IDs (ms)\n[Lower = Faster Execution]",
        [time_id_parquet, time_id_duck, time_id_lance],
        "Average Latency (ms)",
        "ms"
    ),
    (
        f"4. Random Access by Row Offset - {actual_samples} Rows (ms)\n[Lower = Faster Execution]",
        [time_idx_parquet, time_idx_duck, time_idx_lance],
        "Average Latency (ms)",
        "ms"
    ),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)
axes = axes.flatten()

for idx, (title, values, ylabel, unit) in enumerate(metrics_config):
    ax = axes[idx]
    bars = ax.bar(technologies, values, color=colors, width=0.52, edgecolor="#222222", linewidth=0.9)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    
    max_val = max(values) if max(values) > 0 else 1.0
    ax.set_ylim(0, max_val * 1.25)

    for bar in bars:
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            yval + (max_val * 0.025),
            f"{yval:,.2f} {unit}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="semibold"
        )

plt.suptitle(
    f"Storage & Query Performance Evaluation on Open Images Subset (Scale 1x: {total_subset_images:,} Images)",
    fontsize=13,
    fontweight="bold",
    y=0.98
)
plt.tight_layout(rect=[0, 0, 1, 0.95])

output_png = "subset_benchmark_result.png"
plt.savefig(output_png, dpi=300, bbox_inches="tight")
print(f"\n[SUCCESS] Subset benchmark chart saved to: {output_png}")
