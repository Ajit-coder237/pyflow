# PyFlow CSV Data Workbench

The Streamlit demo includes a **Data workbench** page for a bounded, interactive CSV workflow. It is a demonstration feature, not a production ingestion service.

## Workflow

1. Upload a UTF-8 CSV.
2. Validate the header, duplicate column names, row shape, maximum field length, missing cells, duplicate rows and inferred primitive types.
3. Inspect a small preview and schema/quality summary.
4. Select a grouping column and numeric aggregation column.
5. Run a real PyFlow lazy DataFrame query: group-by, count, sum, sort and Top-20.
6. Inspect the optimized plan, sampled preflight summary and stage statistics.

The standard-library CSV parser performs the input-quality scan. PyFlow performs the query execution. The app does not use pandas to execute the pipeline.

## Safety limits

- Maximum upload: 5 MiB.
- Maximum rows: 50,000.
- Maximum columns: 32.
- Maximum individual field: 100,000 characters.
- Thread execution only, at most four workers.
- Per-query memory budget: 64 MiB.
- Temporary files are removed after execution; uploads are not persisted.

These limits are intentionally conservative for free Streamlit hosting. They are application-level guardrails, not a guarantee that every accepted dataset will fit every hosting instance. Users should start with small files.

## Interpreting measurements

The displayed wall time is a single observation for this live run. It is not a benchmark comparison. The Python heap peak is measured with `tracemalloc`; it is not process RSS and does not include every native allocation. Preflight is a sampled estimate, not proof that a workload cannot fail.

## Local development

```powershell
python -m pip install -e .
python -m pip install -r demo/requirements.txt
streamlit run demo/app.py
```

Focused validation tests:

```powershell
python -m pytest tests/test_demo_workbench.py -q
```
