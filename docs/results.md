# Detailed results

Short version: [README](../README.md). Rules fixed before testing: [evaluation_rules.md](evaluation_rules.md).

## Results

**Simulated and real results are separate. All trained models saw simulated data only.**

### Jamming, real recordings

40 jammed recordings (LINKS Foundation; 5 sweep shapes, 7 power settings at 10 MHz plus one per shape at 20 MHz). False alarms are the mean over 4 clean recordings that were not used for calibration. Windows are 1 ms and the target is 1 % false alarms.

| Detector | A: false alarms | A: detected | B: false alarms | B: detected |
|---|---|---|---|---|
| **Simple statistics, largest deviation from clean** | **0.5 %** (worst 1.3 %) | **100 %** | 59 % | 100 % |
| Autocorrelation peak | 6.1 % | 100 % | 5.6 % | 100 % |
| Spectral kurtosis | 1.1 % | 64 % | 1.2 % | 59 % |
| Random forest | 7.9 % | 92 % | 18 % | 100 % |
| Small CNN (24,000 weights) | 28 % | 87 % | 33 % | 100 % |
| Spectrum peak | 26 % | 16 % | 43 % | 100 % |

- **A** is the protocol fixed in advance: one threshold from two clean recordings (one per receiver family). **B** was added after seeing A: each receiver's passband is flattened and calibrated separately. B is exploratory.
- These rates hold only for the two receiver families used here; see the second experiment.
- **The simple statistics beat both trained models on real data**, although the random forest is best in simulation. The models learned an idealised receiver. Real clean spectra have humps of about 5 dB.
- With thresholds taken from simulated clean data, the CNN raises false alarms in over 90 % of real clean windows. Calibration on real clean data is essential.
- The 0.5 % was 1.7 % before the SS-33 clean part was corrected (see evaluation_rules.md). Both numbers rest on 4 recordings from 2 laboratories, so they are rough.
- Jammer type: the CNN calls 79 % of the real sweep windows "chirp" and 17 % "pulsed".
- **Weaker jamming (half real):** real jammed windows added to real clean ones. The simple statistics find 100 % at 0 dB, 93 % at -5 dB, 63 % at -10 dB and nothing useful at -15 dB. The ratio is an upper limit on jammer-to-noise.

### Jamming, simulated

Mean of tone, chirp, noise and pulsed jammers at about 1 % false alarms, against jammer-to-noise ratio in 10 MHz:

| J/N (dB) | -20 | -15 | -10 | -5 | 0 | 5 and above |
|---|---|---|---|---|---|---|
| Simple statistics | 0 % | 25 % | 59 % | 85 % | 98 % | 100 % |
| Random forest | 14 % | 43 % | 73 % | 91 % | 98 % | 100 % |
| Small CNN | 2 % | 24 % | 50 % | 86 % | 100 % | 100 % |

### Spoofing, real recordings

The test looks for a second correlation peak: a true and a false copy of the same satellite.

- **All satellites copied (SS-33):** detected in 28 of 28 windows. Around the start, 11 of 11 snapshots with the spoofer on raise an alarm and 0 of 21 with it off. The first 10 ms snapshot with the spoofer on (52.5 s) already alarms. Snapshots are 0.1 s apart, so the delay is below about 0.1 s.
- **1, 2 or 4 false satellites added (SS-17, 18, 20, 27, 28, 29): 0 % detected.** The false satellites are not in the real sky, so there is no second copy. This test cannot see such an attack.
- False alarms: 1 of 63 clean windows (threshold = highest of 48 calibration windows, not a true 1 % setting).
- In simulation the same test finds 95 % at 1.3 % false alarms. Every simulated spoofer copied at least one visible satellite, so that figure is optimistic.

### Outdoor test (Jammertest 2025, Norway): no usable score yet

232 snapshots were run through the frozen detectors ([results/jammertest.json](../results/jammertest.json)). The set has **no clean class**, so the false-alarm rate is unknown. The simple statistics alarm on nearly everything there, including a -50 dBm transmission, so the thresholds do not carry over to that receiver. Two useful findings:

- Strong tones sat exactly on the centre frequency, where removing the mean deletes them. A separate `Centre-frequency tone` check now sees them, but gives about 15 % false alarms on clean recordings and is not ready for use.
- Wide-band PRN jamming triggers most statistics at every power from 15 to 47 dBm in one test sequence, while another PRN recording (30 dBm) is missed by three of them.

## Second experiment: receivers never seen before

Papers report that detectors must be adapted to each receiver ([literature_gaps.md](literature_gaps.md)). We asked whether a detector whose threshold comes from theory alone (white noise) keeps 1 % false alarms on a new receiver without any clean recording from it. Method, test and success rule were fixed first ([PREREG_unseen_receivers.md](test_plan_unseen_receivers.md)).

**The pre-set goal was not met.**

![unseen receivers](../results/unseen.png)

| Rule fixed in advance | Goal | Self-whitened test | Met? |
|---|---|---|---|
| Receivers with at most 3 % false alarms | 80 % | 11 of 22 (50 %) | no |
| Median false-alarm rate | 2 % | 2.8 % | no |
| Detection of tone, chirp, pulse at J/N 0 dB | 90 % | 100 % | yes |
| More receivers within 3 % than useful baselines | all | spectral kurtosis 21, CNN 18, no whitening 17, random forest 15 | no |

| Detector | Within 3 % (of 22) | of 10 receiver types | of 12 tags | Detected at 0 dB* |
|---|---|---|---|---|
| Self-whitened test | 11 | 6 | 5 | 100 % |
| Same four statistics, no whitening | 17 | 6 | 11 | 100 % |
| Spectral kurtosis | 21 | 9 | 12 | 52 % |
| Small CNN | 18 | 7 | 11 | 68 % |
| Random forest | 15 | 4 | 11 | 91 % |
| Time-domain kurtosis | 3 | 3 | 0 | 89 % |
| Goodness of fit | 2 | 2 | 0 | 65 % |
| Our best detector so far ("simple statistics") | 1 | 1 | 0 | 100 % |
| Spectrum peak | 0 | 0 | 0 | - |

\* Mean of tone, chirp and pulse, counted only on receivers where that detector stays within 3 %, so the groups differ (1 to 7 receivers). Jammers are simulated and added to real recordings. This column was worked out afterwards. The baselines are our own versions, not the authors' code.

What we learned:

- **Whitening did not help.** It mainly added false alarms on the 1-bit tags. Leaving it out gives the best balance here, but that is seen after the fact and needs fresh receivers to confirm.
- **The best detector of the first experiment does not travel.** Its 0.5 % false alarms held on the two receiver families it was calibrated on; elsewhere it alarms almost always.
- **Several public "clean" recordings contain steady tones.** Four of the 10 receiver types alarm in 83-100 % of windows. CTTC 2013 has a line at +580 kHz with about 20 % of all power in every window; USRP B205 has one at -418 kHz (4 %); IFEN SX3 and USRP 2950 show several weaker lines. These may be receiver spurs or real interference; we cannot tell which. On the 6 types without such lines, false alarms are 0-1.8 %.
- So part of the false-alarm problem is in the test data. A blind detector cannot tell a receiver's own spur from a jammer's tone.
- Flat wide-band noise jamming is not detected, as expected in advance.

"Not published before" cannot be claimed beyond this: our searches (listed in literature_gaps.md) did not find a false-alarm test of blind detectors over this many public receivers.

## Data

Nothing needed an account. Only small parts of each file were downloaded.

| Set | Used for | Licence | Note |
|---|---|---|---|
| [LINKS Foundation L1 recordings](https://zenodo.org/records/14851184), 17 Zenodo records | clean + 5 sweep jammers, 10 and 20 MHz | CC BY 4.0 | first 0.3-2.3 s of each file |
| [Tuni2025 GPS](https://zenodo.org/records/17413258) and [Galileo](https://zenodo.org/records/17249902) spoofing | clean + spoofed, 50 MHz | CC BY 4.0 | 10 ms snapshots |
| [ION SDR sample files](https://sdr.ion.org/api-sample-data.html) (8 receivers) | unseen receivers | no general licence stated on the page | 40 pieces each |
| [USRP B205 recording](https://zenodo.org/records/6394603) | unseen receiver | CC BY 4.0 | |
| [GNSS-SDR CTTC 2013](https://gnss-sdr.org/my-first-fix/) | unseen receiver | none seen | first seconds |
| [Albatross tags](https://zenodo.org/records/4266994) | 12 unseen 1-bit receivers | CC BY-SA 4.0 | 100 snapshots of 4 ms each |
| [Fraunhofer IIS Jammertest 2025](https://github.com/FelixOtt94/FraunhoferIIS_Jammertest2025) | outdoor check | CC BY-NC-SA 4.0 (non-commercial) | 13 of 86 files sampled |

Problems found in the published data:

- **TUNI C-5, C-7 and "C-7 multipath" are the same recording** (`check_duplicates.py`). Using one to calibrate and another to test would be leakage.
- TUNI samples are big-endian int16, not 32-bit float as documented.
- TUNI SS-33: the spoofer starts at 52.5 s, not about 70 s, and flickers until 55 s.
- TUNI SS-17/18/27/28: the satellites that appear do not match the listed PRNs. PRN 1 is absent in all four.
- LINKS jammed files open with a loud transient of about 20 ms.

Not used: TEXBAT (the server's certificate failed verification), OAKBAT (77 GB, Globus transfer), Zenodo 13846381 (password on request), Zenodo 4629685 (simulated). Not tried yet: [Jammertest 2024 receiver logs](https://zenodo.org/records/15911589) (375 MB, signal strength and AGC, GPL-3.0).

## Limits

- Real jamming here is **sweeps only, from one laboratory set-up**. Tones, noise and pulses are tested in simulation only.
- Few independent clean recordings: 2 for calibration, 4 for testing. Windows in one recording are not independent.
- LINKS files cover only their first seconds; day-long drift is untested.
- No receiver observables (C/N0 over time, AGC) are used yet.
- No spoofer that takes over smoothly with aligned code phase.
