# Sample recordings

`samples.npz` holds short excerpts of two public data sets, both licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Arrays | Source | Changes |
|---|---|---|
| `calibration`, `clean`, `jam_*` | LINKS Foundation, GNSS L1 recordings at 10 MHz: [clean](https://zenodo.org/records/14851184), [triangular](https://zenodo.org/records/14859381), [tick](https://zenodo.org/records/14858974), [linear narrow](https://zenodo.org/records/14850872) | 20 or 100 ms cut out |
| `spoof_*` | S. M. Ur Rahman, Tampere University, [Tuni2025 GPS spoofing, SS-33](https://zenodo.org/records/17249727) | 10 ms cut out, resampled from 50 to 10 MHz, rescaled |

`calibration` and `clean` are different parts of the same recording. The arrays hold I and Q in the last axis.
