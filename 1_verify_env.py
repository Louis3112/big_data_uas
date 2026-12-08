import sys
import shutil
import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import lancedb

print(f"Python version : {sys.version.split()[0]}")
print(f"DuckDB version : {duckdb.__version__}")
print(f"PyArrow version: {pa.__version__}")
print(f"LanceDB version: {lancedb.__version__}")
print("-" * 40)

# 1. Test PyArrow (Create array of structs for present 1 pict)
sample_data = pa.table({
    "ImageID": ["img_001", "img_002"],
    "objects": [
        [{"label": "car", "conf": 0.98}, {"label": "person", "conf": 0.85}],
        [{"label": "dog", "conf": 0.92}]
    ]
})
print("[OK] PyArrow Nested Table test created successfully")

# 2. Test DuckDB (Query to PyArrow Table & Vectorized UNNEST)
con = duckdb.connect()
row_count = con.execute("""
    SELECT COUNT(*)
    FROM (
        SELECT UNNEST(objects) FROM sample_data
    )
""").fetchone()[0]
assert row_count == 3, "DuckDB failed to process UNNEST"
print("[OK] DuckDB Vectorized Engine worked successfully")

# 3. Test LanceDB: Ingestion tabel Arrow & Point Lookup
db_path = "./.tmp_lance_verify"
db = lancedb.connect(db_path)
tbl = db.create_table("test_table", data=sample_data, mode="overwrite")
lance_res = tbl.to_arrow()
assert len(lance_res) == 2, "LanceDB failed to save or read data"
print("[OK] LanceDB Native Storage worked successfully")

# Clean temp files
shutil.rmtree(db_path, ignore_errors=True)

print("-" * 40)
print("All dependencies are ready for Open Image experiment")

