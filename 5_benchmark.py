import os
import time
import random
import duckdb
import lancedb
import lance
import matplotlib.pyplot as plt

# =====================================================================
# 1. PATH CONFIGURATION & DISK SIZE FUNCTION
# =====================================================================
OUTPUT_DIR = "dataset_processed"
DUCKDB_PATH = os.path.join(OUTPUT_DIR, "open_images.duckdb")
PARQUET_PATH = os.path.join(OUTPUT_DIR, "open_images.parquet")
LANCEDB_PATH = os.path.join(OUTPUT_DIR, "open_images_lance")

ITERATIONS = 3
NUM_SAMPLES = 500       # 500 random samples

def get_mb(path):
    if not os.path.exists(path):
        return 0.0
    if os.path.isfile(path):
        return os.path.getsize(path) / (1024 * 1024)
    return sum(
        os.path.getsize(os.path.join(r, f))
        for r, _, fs in os.walk(path)
        for f in fs
    ) / (1024 * 1024)

print("=" * 75)
print("FULL BENCHMARK & VISUALIZATION WITH ~1.74 MILLION NESTED OPEN IMAGES")
print("=" * 75)

mb_parquet = get_mb(PARQUET_PATH)
mb_duck = get_mb(DUCKDB_PATH)
mb_lance = get_mb(LANCEDB_PATH)

print(f"Disk Size -> Parquet: {mb_parquet:.2f} MB | DuckDB: {mb_duck:.2f} MB | LanceDB: {mb_lance:.2f} MB")

# =====================================================================
# 2. INITIATION & MEMORY CONFIGURATION (12 GB RAM SAFE)
# =====================================================================
con_duck = duckdb.connect(DUCKDB_PATH, read_only=True)
con_duck.execute("SET memory_limit = '6GB';")
con_duck.execute("PRAGMA threads = 4;")

db_lance = lancedb.connect(LANCEDB_PATH)
tbl_lance = db_lance.open_table("image_metadata")

# Open low-level Lance dataset for zero-copy integration via DuckDB/Arrow
lance_ds_path = os.path.join(LANCEDB_PATH, "image_metadata.lance")
lance_dataset = lance.dataset(lance_ds_path)

total_images = con_duck.execute("SELECT COUNT(*) FROM image_metadata;").fetchone()[0]
print(f"Total verified unique images : {total_images:,} rows")

# Pick 500 deterministic random ImageIDs via DuckDB hash ordering
sampled_rows = con_duck.execute(f"""
    SELECT ImageID FROM image_metadata 
    ORDER BY hash(ImageID) 
    LIMIT {NUM_SAMPLES};
""").fetchall()
sampled_ids = [r[0] for r in sampled_rows]
id_list_sql = ",".join(f"'{i}'" for i in sampled_ids)

# Create 500 random row position indices to test O(1) offset lookup
random.seed(42)
sampled_indices = random.sample(range(total_images), NUM_SAMPLES)
idx_list_sql = ",".join(str(i) for i in sampled_indices)

# Ensure BTree Scalar Index is active on ImageID column in LanceDB
print("Ensuring Scalar Index (BTree) on ImageID column in LanceDB...")
try:
    tbl_lance.create_scalar_index("ImageID", index_type="BTREE", replace=True)
    print("[OK] Scalar Index BTree activated.")
except Exception as e:
    print(f"[INFO] Skipping scalar index creation: {e}")

print("-" * 75)

def measure_latency(func, runs=ITERATIONS):
    func()  # 1x Warm-up run
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        func()
        times.append((time.perf_counter() - t0) * 1000)
    return sum(times) / len(times)

# =====================================================================
# 3. LATENCY BENCHMARK EXECUTION (OLAP, ID LOOKUP, OFFSET ACCESS)
# =====================================================================
# --- TEST 1: Heavy OLAP Aggregation ---
print("\n[TEST 1] Executing Heavy OLAP Aggregation (Unnest & Group By)...")
olap_sql = """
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
time_olap_duck = measure_latency(lambda: con_duck.execute(olap_sql.format(source_table="image_metadata")).fetchall())
print(f" -> DuckDB Native   : {time_olap_duck:8.2f} ms")

time_olap_parquet = measure_latency(lambda: con_duck.execute(olap_sql.format(source_table=f"read_parquet('{PARQUET_PATH}')")).fetchall())
print(f" -> Parquet (Local) : {time_olap_parquet:8.2f} ms")

time_olap_lance = measure_latency(lambda: con_duck.execute(olap_sql.format(source_table="lance_dataset")).fetchall())
print(f" -> LanceDB         : {time_olap_lance:8.2f} ms")

# --- TEST 2: Point Lookup by ImageID ---
print(f"\n[TEST 2] Running Point Lookup by String ID ({NUM_SAMPLES} Random ImageID)...")
time_id_duck = measure_latency(lambda: con_duck.execute(f"SELECT * FROM image_metadata WHERE ImageID IN ({id_list_sql});").fetchall())
print(f" -> DuckDB Native   : {time_id_duck:8.2f} ms")

time_id_parquet = measure_latency(lambda: con_duck.execute(f"SELECT * FROM read_parquet('{PARQUET_PATH}') WHERE ImageID IN ({id_list_sql});").fetchall())
print(f" -> Parquet (Local) : {time_id_parquet:8.2f} ms")

time_id_lance = measure_latency(lambda: tbl_lance.search().where(f"ImageID IN ({id_list_sql})").limit(NUM_SAMPLES).to_arrow())
print(f" -> LanceDB         : {time_id_lance:8.2f} ms")

# --- TEST 3: Random Row Access by Offset ---
print(f"\n[TEST 3] Running Random Row Offset Access ({NUM_SAMPLES} random rows)...")
time_idx_duck = measure_latency(lambda: con_duck.execute(f"SELECT * FROM image_metadata WHERE rowid IN ({idx_list_sql});").fetchall())
print(f" -> DuckDB Native   : {time_idx_duck:8.2f} ms")

time_idx_parquet = measure_latency(lambda: con_duck.execute(f"""
    SELECT * FROM read_parquet('{PARQUET_PATH}', file_row_number=true) 
    WHERE file_row_number IN ({idx_list_sql});
""").fetchall())
print(f" -> Parquet (Local) : {time_idx_parquet:8.2f} ms")

time_idx_lance = measure_latency(lambda: lance_dataset.take(sampled_indices))
print(f" -> LanceDB (take)  : {time_idx_lance:8.2f} ms")

con_duck.close()

# Print Final Summary Table in Terminal
print("\n" + "=" * 75)
print("EVALUATION RESULT VIA 1.74 MILLION IMAGES FOR EACH TECHNOLOGY")
print("=" * 75)
print(f"{'Evaluation Metrics':<36} | {'Parquet':<11} | {'DuckDB':<11} | {'LanceDB':<11}")
print("-" * 75)
print(f"{'1. Disk Storage Size (MB)':<36} | {mb_parquet:<11.2f} | {mb_duck:<11.2f} | {mb_lance:<11.2f}")
print(f"{'2. Heavy OLAP Aggregation (ms)':<36} | {time_olap_parquet:<11.2f} | {time_olap_duck:<11.2f} | {time_olap_lance:<11.2f}")
print(f"{'3. Point Lookup by ImageID (ms)':<36} | {time_id_parquet:<11.2f} | {time_id_duck:<11.2f} | {time_id_lance:<11.2f}")
print(f"{'4. Random Access by Row Offset (ms)':<36} | {time_idx_parquet:<11.2f} | {time_idx_duck:<11.2f} | {time_idx_lance:<11.2f}")
print("=" * 75)

# =====================================================================
# 4. GENERATE 4-PANEL CHART (2x2 GRID) USING MATPLOTLIB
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
        f"3. Point Lookup by ImageID - {NUM_SAMPLES} IDs (ms)\n[Lower = Faster Execution]",
        [time_id_parquet, time_id_duck, time_id_lance],
        "Average Latency (ms)",
        "ms"
    ),
    (
        f"4. Random Access by Row Offset - {NUM_SAMPLES} Rows (ms)\n[Lower = Faster Execution]",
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
    f"Storage & Query Performance Evaluation on Open Images Train ({total_images:,} Nested Images)",
    fontsize=13,
    fontweight="bold",
    y=0.98
)
plt.tight_layout(rect=[0, 0, 1, 0.95])

output_png = "benchmark_result.png"
plt.savefig(output_png, dpi=300, bbox_inches="tight")
print(f"\n[SUCCESS] Full-scale benchmark chart saved to: {output_png}")
