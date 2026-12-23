# Open gaps in GNSS interference detection (searched 2026-12-23)

Read as abstracts, open-access text and search extracts, not full journal papers unless said. "Not found" means only: not found by the searches at the bottom.

| # | Gap | Evidence | Who has tried | Open data and this laptop enough? | How to measure |
|---|---|---|---|---|---|
| 1 | **False alarms on a receiver never seen before, without a clean calibration recording** | [Jammertest 2025 analysis](https://arxiv.org/html/2608.15819): simulation-only pretraining reaches 38 %, needs adapting to the real receiver; no clean class, no false-alarm rate. [Lightweight classifier](https://arxiv.org/pdf/2607.28404): methods suffer as the front end changes; thresholds need calibration. [DLR railway](https://elib.dlr.de/137120/1/Detection-of-GNSS-Interference-in-Safety-Critical-Railway-Applications-using-Commercial-Receivers_3.pdf): calibration per installation | [Goodness of fit](https://www.semanticscholar.org/paper/Methods-of-goodness-of-fit-for-GNSS-interference-Motella-Presti/937fa79cba8bb2b432167472ae99d785f6b94090), [kurtosis and others compared](https://insidegnss.com/listening-for-rf-noise/), [Stanford automatic site calibration on receiver outputs](https://arxiv.org/html/2509.13600v2) | **Yes**: about 20 different public receivers | false-alarm rate per unseen receiver at a nominal 1 % |
| 2 | Spoofing check from one ~10 ms snapshot and one antenna, using orbit data | [Fraunhofer snapshot paper](https://www.iis.fraunhofer.de/content/dam/iis/de/doc/lv/los/lokalisierung/SatNAV/ION2020___Blind_Spoofing_Detection_for_Multi_Antenna_Snapshot_Receivers_using_Machine_Learning_Techniques.pdf): needs an antenna array; [Doppler metric](https://link.springer.com/article/10.1007/s42401-026-00509-7): needs tracking over time | [IMDEA](https://dspace.networks.imdea.org/bitstream/handle/20.500.12761/813/wowmom_20_camera_ready.pdf?sequence=1) (LSTM on Doppler) | Partly: TUNI only, and its false satellites are ones not in the sky, so orbit data makes it easy | detection against number of false satellites |
| 3 | Spoofing models fail on another data set | [cross-testing](https://helda.helsinki.fi/server/api/core/bitstreams/41bcb688-a5fb-41f4-8717-c3a1c5ec58d7/content), [MC-Transformer](https://www.mdpi.com/1424-8220/26/23/7411) | Several groups; crowded | No: TEXBAT certificate, OAKBAT size | leave-one-data-set-out accuracy |
| 4 | Unknown jammer types | [review](https://arxiv.org/pdf/2510.27576) | meta-learning, few-shot | Partly: few real non-sweep jammers | leave-one-type-out detection |
| 5 | Several jammers at once | [Jammertest 2025](https://arxiv.org/html/2608.15819), [segmentation](https://arxiv.org/pdf/2610.02908) | the same groups | Hard without a GPU | separation error |
| 6 | Hidden overlap between train and test in public data | our own finding: three TUNI "recordings" are one; [some studies train on both test sets](https://link.springer.com/article/10.1186/s43020-026-00199-8) | no systematic audit found | Partly | share of duplicated recordings |

**Chosen: gap 1.** It is the failure our baseline showed, the papers name it, the data are open, and it needs no GPU.

**What was not found:** a detector whose threshold comes from theory alone (no clean recording, no training on real data) tested for false alarms on many different real receivers. Whitening before detection, goodness-of-fit tests and spectral kurtosis are all old ideas; only the combination and the many-receiver test could be new.

## Searches

Web: domain shift and false alarms in GNSS jamming detection; snapshot Doppler/ephemeris spoofing; Tuni2025 results; LINKS data use; cross-dataset leakage TEXBAT/OAKBAT; GitHub/Reddit GNSS spoofing detectors (no useful Reddit thread came up); CFAR/coloured noise/goodness of fit; unseen-receiver calibration; autoregressive prewhitening; leave-one-receiver-out. Zenodo: 13 keyword searches. Not searched: paywalled IEEE/ION full texts, patents, non-English work.
