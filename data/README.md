# SJ-SA daily flight reports

Download the [SJ-SA archives for May 21–27, 2024](https://github.com/Faniche/cafad-rebuild/releases/tag/sj-sa-2024-05) from GitHub Releases. Each file contains one day's merged CSV before trajectory repair and anomaly labeling. Extraction preserves the original report order, duplicate reports, number formatting, and line endings.

Save the files you need in this directory alongside `daily_lossless.py`.

| Date | Archive |
|---|---|
| May 21 | [0521.adsc](https://github.com/Faniche/cafad-rebuild/releases/download/sj-sa-2024-05/0521.adsc) |
| May 22 | [0522.adsc](https://github.com/Faniche/cafad-rebuild/releases/download/sj-sa-2024-05/0522.adsc) |
| May 23 | [0523.adsc](https://github.com/Faniche/cafad-rebuild/releases/download/sj-sa-2024-05/0523.adsc) |
| May 24 | [0524.adsc](https://github.com/Faniche/cafad-rebuild/releases/download/sj-sa-2024-05/0524.adsc) |
| May 25 | [0525.adsc](https://github.com/Faniche/cafad-rebuild/releases/download/sj-sa-2024-05/0525.adsc) |
| May 26 | [0526.adsc](https://github.com/Faniche/cafad-rebuild/releases/download/sj-sa-2024-05/0526.adsc) |
| May 27 | [0527.adsc](https://github.com/Faniche/cafad-rebuild/releases/download/sj-sa-2024-05/0527.adsc) |

## Extract one day

Use CPython 3.10 or later. The extraction script uses only the standard library. The ADSC01 format encodes the CSV in 96 MiB blocks and compresses each block with LZMA2.

```sh
python daily_lossless.py unpack 0521.adsc adsbrawdata_0521.csv
```

For a different day, replace both occurrences of `0521` with the corresponding date. Allow about 42 GiB of free space per day or 265 GiB for the full week. The output filesystem must support hard links. The script will not overwrite an existing file. Only unpack archives from a trusted source.

## Verify the files

The script verifies each block and the SHA-256 digest of the complete CSV during extraction. For a single day, compare the reported digest with that day's entry in [CSV_SHA256SUMS](CSV_SHA256SUMS).

For the full week, run `sha256sum -c SHA256SUMS` in this directory to verify all seven archives, the extraction script, and the CSV checksum list. After extracting all seven days, run `sha256sum -c CSV_SHA256SUMS` to verify the CSV files.
