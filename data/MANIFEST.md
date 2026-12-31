# Treasury zero curves

VERIFIED on 2026-12-30 against the staged [Federal Reserve Board nominal yield curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) research data and the series dictionary in the [GSW CSV](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv). This is a revisable staff research series. The vintage here is identified by the final observation and archive digest. The original retrieval timestamp could not be confirmed.

| File | Observation dates | Data rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| Staged feds200628.csv.gz | 1961-06-14 to 2026-12-18 | 17,093 | 100 | `7bef895bfc687ab9ac9c801cc6548c934a184d08b7abc4a662ec8e9199eaa0e5` |
| [gsw.csv](gsw.csv) | 2000-01-03 to 2026-12-18 | 7,035 | 31 | `91c8b694e22a23e9efd6ae83055221886e3efb9d73291b39623bbde012c0b8bc` |

Skip the nine lines before the source header. Keep dates from 2000-01-01 onward in source order. Write Date followed by SVENY01 through SVENY30 without numeric reformatting, UTF-8, comma separators and LF endings. The yield fields are continuously compounded percentages for maturities of 1 through 30 years. Divide by 100 once for decimal rates. All 30 values are missing on 291 dates. The remaining 6,744 dates are complete. The benchmark selects the final complete row of each calendar month, including the partial final month.

The MBSOAS01 files in manifest.json are synthetic regression fixtures only. The oversized scale fixture is reproducible locally from generate_data.py and excluded from Git.
