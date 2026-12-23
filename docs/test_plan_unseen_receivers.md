# Test plan fixed before scoring: jamming detection on receivers never seen before

**Question.** Can a detector keep its promised false-alarm rate on a new receiver with no clean recording from it?

**Method ("self-whitened test").** One window of 8192 complex samples at the receiver's own rate. (1) Estimate the smooth spectrum from that same window and divide it out, keeping narrow lines. (2) Compute four statistics: strongest spectral line, strongest repetition (autocorrelation, lags below 0.9 ms so the GPS code itself does not count), pulsing (variation of short-time power), spectral kurtosis. (3) Turn each into a p-value using simulated WHITE noise only, and alarm on the smallest, corrected so that the total is 1 %. (4) A line only counts above -20 dB of the total power, since weaker ones are common receiver spurs and harmless.

**Development data (may be looked at):** simulation, all LINKS and TUNI recordings.

**Held-out receivers (not scored until the method is frozen):** ION sample set (HackRF, RTL-SDR, LimeSDR, BladeRF, IFEN SX3, SiGe, SJTU, USRP 2950, NTLab, Fraunhofer Flexiband, LabSat), GNSS-SDR CTTC 2013, USRP B205mini 2022, and 10 albatross tags (1-bit). A recording is dropped only if it cannot be downloaded or decoded, or is not L1, decided before scoring. Up to 400 windows each. They are treated as clean; nobody has certified that.

**Detection test.** Simulated tone, chirp and pulsed jammers added to the held-out multi-bit recordings at J/N -20 to +10 dB, then rounded to the original steps. Noise-like jammers are reported separately: a flat wide one cannot be told from noise without a reference, so the method is expected to miss them. Real LINKS jammed recordings are reported too, as development data.

**Baselines, on the same windows (own re-implementations):** time-domain kurtosis; chi-square goodness of fit to a Gaussian; spectral kurtosis; spectrum peak; the four statistics without whitening (all with white-noise thresholds). Also the CNN, random forest and anomaly score with thresholds from the development receivers.

**Success, all four needed:**
1. False alarms at most 3 % on at least 80 % of held-out receivers.
2. Median false-alarm rate over receivers at most 2 %.
3. Mean detection of tone, chirp and pulse at least 90 % at J/N = 0 dB.
4. More receivers within 3 % than every baseline that detects at least 50 % at 0 dB.

One run on the held-out set. Any later change is reported as a separate, exploratory result.

## Frozen before any held-out scoring (2026-12-23)

- Method file `rfi/selfwhite.py`, sha256 (before the code was reformatted for this repository) starts `f66f23d95259913c`. Changes made during development: correction for the occupied bandwidth; first and last 256 samples ignored for pulsing and kurtosis.
- Development result: false alarms 0.3-4.3 % on 6 clean recordings, 40 of 40 real jammed LINKS recordings detected.
- Dropped before scoring: LabSat (computer-generated, no receiver) and Flexiband (simulator signal, packed USB frames not decoded).
- Baselines with trained models are recalibrated on all development clean recordings at the same window length. Simulated jammers are defined relative to the sampling rate, so every receiver gets the same shapes.
- NTLab dropped: no GPS satellite visible under any bit packing tried, so the file is not decoded. SiGe holds only 4 distinct values, so it counts as 2-bit and gets no injected jammers. (Both decided before scoring.)
- Final held-out list: 10 receiver types (HackRF, RTL-SDR, LimeSDR, BladeRF, IFEN SX3, SiGe, SJTU, USRP 2950, USRP B205, CTTC) and 12 tags of one design (3 more stationary tags were in the archive; AF31 yielded none). Because the tags share a design, the result is also given for the 10 types alone.
- Method hash at scoring time: f66f23d95259913c

## After the first run started

- The first run stopped with an error at the first albatross tag (AF13): some tag snapshots contain no signal, all samples being equal (1-6 % of windows). Windows with no signal at all are now skipped for all methods. The method file is unchanged; results for the 8 receivers finished before the error were already visible (6 fine, CTTC and IFEN SX3 failing).
