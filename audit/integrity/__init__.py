"""Results-integrity tooling: audited repairs of committed result tables and the SD export.

`repair`   restore selected rows of a results parquet from an earlier git revision, with
           checks that nothing outside the selection changes.
`sd_table` regenerate the per-cell mean / sample-SD / population-SD export.
"""
