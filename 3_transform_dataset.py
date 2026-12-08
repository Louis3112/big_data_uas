import os
import time
import shutil
import duckdb
import lancedb

CSV_DIR = "dataset_open_images"
OUTPUT_DIR = "dataset_processed"
BBOX_CSV = os.path.join(CSV_DIR, "oidv6-train-annotations-bbox.csv")
CLASSES_CSV = os.path.join(CSV_DIR, "class-descriptions-boxable.csv")

DUCKDB_PATH = os.path.join(OUTPUT_DIR, "open_images.duckdb")
PARQUET_PATH = os.path.join(OUTPUT_DIR, "open_images.parquet")
LANCEDB_PATH = os.path.join(OUTPUT_DIR, "open_images_lance")
TEMP_DIR = os.path.join(OUTPUT_DIR, ".duckdb_temp")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

print("=" * 65)
print("1. TRANSFORMING OUT-OF-CORE VIA DUCKDB (LIMIT 6 GB RAM)")
print("=" * 65)

start_time = time.time()
con = duckdb.connect(DUCKDB_PATH)

# CONFIG SAFE-GUARD FOR RAM 12 GB
con.execute("SET memory_limit = '6GB';")
con.execute(f"SET temp_directory = '{TEMP_DIR}';")
con.execute("SET max_temp_directory_size = '20GB';")
con.execute("SET preserve_insertion_order = false;")
con.execute("PRAGMA threads = 4;")

# 1. Load class dictionaries via pure Python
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
print(f"[OK] Class dictionaries loaded: {len(class_rows)} object categories")


# Execute transformation with strict_mode=false on BBOX_CSV
transform_sql = f"""
CREATE OR REPLACE TABLE image_metadata AS
WITH raw_boxes AS (
    SELECT 
        b.ImageID,
        COALESCE(c.class_name, b.LabelName) AS class_name,
        b.LabelName AS label_code,
        b.Confidence::FLOAT AS confidence,
        [b.XMin::FLOAT, b.XMax::FLOAT, b.YMin::FLOAT, b.YMax::FLOAT] AS bbox,
        (b.IsOccluded = 1) AS is_occluded
    FROM read_csv(
        '{BBOX_CSV}',
        header = true,
        delim = ',',
        strict_mode = false,
        ignore_errors = true,
        parallel = true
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
GROUP BY ImageID;
"""

print("Starting aggregation of 14.6 million rows...")
con.execute(transform_sql)
elapsed_transform = time.time() - start_time

total_images = con.execute("SELECT COUNT(*) FROM image_metadata;").fetchone()[0]
print(f"[OK] Data saved on DuckDB: {total_images:,} unique images")
print(f"Transformation duration: {elapsed_transform:.2f} seconds\n")

print("=" * 65)
print("2. EXPORT TO PARQUET (STREAMING EXPORT)")
print("=" * 65)
start_parquet = time.time()
con.execute(f"""
    COPY image_metadata TO '{PARQUET_PATH}' 
    (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 122880);
""")
print(f"[OK] Data saved on Parquet: ({time.time() - start_parquet:.2f} seconds)\n")

print("=" * 65)
print("3. INGESTION TO LANCEDB VIA STREAMING FROM DuckDB")
print("=" * 65)
start_lance = time.time()

reader = con.sql("SELECT * FROM image_metadata;").to_arrow_reader(batch_size=100000)

db_lance = lancedb.connect(LANCEDB_PATH)
tbl_lance = db_lance.create_table(
    "image_metadata", 
    data=reader, 
    mode="overwrite"
)
print(f"[OK] Data saved on LanceDB: ({time.time() - start_lance:.2f} seconds)")

con.close()
shutil.rmtree(TEMP_DIR, ignore_errors=True)

def get_mb(p):
    if os.path.isfile(p):
        return os.path.getsize(p) / (1024 * 1024)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs) / (1024 * 1024)

print("\n" + "=" * 65)
print("Size of each dataset after being transformed")
print("=" * 65)
print(f"DuckDB   : {get_mb(DUCKDB_PATH):.2f} MB")
print(f"Parquet  : {get_mb(PARQUET_PATH):.2f} MB")
print(f"LanceDB  : {get_mb(LANCEDB_PATH):.2f} MB")
print("=" * 65)
