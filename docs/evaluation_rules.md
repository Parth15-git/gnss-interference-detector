# Problem statement and evaluation rules

Written before any detector was scored on real recordings. Changes after that point are listed at the bottom.

## Question

Given a very short piece of raw signal from a GNSS antenna, is somebody interfering with it, and how?

## Inputs

| Track | Window | What the detector may use |
|---|---|---|
| Jamming | 1 ms of complex IQ, centred on 1575.42 MHz, resampled to 10 MHz | shape of the signal only: every window is mean-removed and scaled to unit power |
| Spoofing | 10 ms of the same IQ | GPS L1 C/A correlation peaks for PRN 1-32 |

Absolute level is thrown away on purpose. In public data sets the recording level often gives the class away, and it means nothing on another receiver. A deployed receiver should add its own AGC trend as a separate input.

## Classes

- `clean`
- jamming: `tone` (CW), `chirp` (all sweeps: saw-tooth, triangular, tick), `noise` (band-limited), `pulsed`
- `spoof`: counterfeit GPS signals on top of, or replacing, the real ones

## Metrics

1. **Detection rate at 1 % false alarms per window** (main number), and ROC AUC.
2. **The false-alarm rate actually obtained** on clean recordings that were not used to set the threshold. A detection rate without this is not reported.
3. **Detection rate against jammer-to-noise ratio** (simulated, J/N in the 10 MHz band; J/S is about 25 dB higher for a satellite at C/N0 45 dB-Hz).
4. **Detection delay** for a spoofer that starts part-way through a real recording.
5. Jammer type confusion matrix.

Uncertainty is counted per **recording**, because windows of one recording are not independent.

## Rules fixed in advance

- **Training uses simulated signals only.** Real recordings are never trained on, so no real recording can leak into the model.
- **Threshold setting:** real clean windows from calibration recordings only: LINKS 10 MHz clean and TUNI C-5. (A threshold from simulated noise is reported next to it, to show what calibration buys.)
- **False-alarm test:** the other clean recordings (LINKS 20 MHz clean, TUNI C-7, C-7 multipath, C-1, C-3, and SS-33 before the spoofer starts).
- **Detection test:** all jammed LINKS recordings, all TUNI spoofed recordings.
- No tuning on the test recordings. Model size, features and window length are chosen on simulated validation data.
- Simulated and real results are always in separate tables.

## Changes made after the rules were written

- **TUNI C-7 and C-7 multipath removed from the false-alarm test.** `check_duplicates.py` shows that they contain exactly the same samples as C-5, which sets the threshold. Found before any detector was scored on real data.
- **First 50 ms of jammed LINKS files dropped.** They open with a loud ~20 ms transient; the clean files' first 200 ms had already been skipped, so the comparison was uneven. Found after a first look at the results.
- **Protocol B added** (whitening and calibration per receiver, same models), after protocol A showed many false alarms on receivers whose passband is not flat. Protocol A stays the main result because it was fixed first.
- **SS-33 clean part cut at 50 s instead of 60 s.** The readme says the spoofer starts at about 70 s, but the received level jumps between 52 and 55 s. Found after the first run.
- **Separate check for a tone at exactly the centre frequency.** Outdoor CW recordings showed that removing the mean also removes such a tone.
- **No J/N given for real LINKS files.** The recording gain adapts, so the level does not tell the jammer power. In the "mixed" test the stated ratio is an upper limit on J/N.
