# GNSS interference detector

Finds GPS **jamming** in 1 ms of raw radio signal and **spoofing** in 10 ms. Tested on public real-world recordings, including 22 receivers the detectors had never seen.

![Clean signal and three real jammers](docs/demo.png)

*Real recordings. Top: these jammers are too weak to see clearly in the spectrum. Bottom: they repeat themselves, so comparing the signal with a shifted copy gives them away.*

## Try it

```
pip install -r requirements.txt
python examples/demo.py
```

The demo uses short real recordings that come with the repository, so nothing else has to be downloaded:

```
JAMMING, 1 ms windows, real recordings
  clean                        alarm in  0 of 20 windows
  jammer: triangular sweep     alarm in 20 of 20 windows
  jammer: tick sweep           alarm in 20 of 20 windows
  jammer: narrow sweep         alarm in 20 of 20 windows
SPOOFING, one 10 ms window each, real recording
  before the spoofer           second correlation peak  3.7 (limit 4.79): no alarm
  spoofer on                   second correlation peak  9.1 (limit 4.79): ALARM
```

On your own recording, with a clean one from the same receiver to set the thresholds:

```
python scripts/detect.py recording.bin --fs 10e6 --format int8 --clean clean.bin --spoof
```

## How it works

1. **Normalise.** Mean and level are removed, so recording gain cannot give the answer away.
2. **Look for jamming.** Ten classical statistics (spectral kurtosis, autocorrelation, spectrum shape and others) are compared with clean data. A random forest and a small CNN on spectrograms, both trained on simulated signals only, are the learned alternatives.
3. **Look for spoofing.** A correlator searches for all 32 GPS satellites. A true and a counterfeit copy of the same satellite show up as two peaks.

The simulator generates GPS L1 C/A signals, four jammer families, a simple spoofer and random receiver front ends.

## Results on real recordings

![Results](results/results.png)

| Jamming detector (1 % false alarms wanted) | Jammed windows found | False alarms |
|---|---|---|
| **Classical statistics** | **100 %** | **0.5 %** |
| Random forest | 92 % | 7.9 % |
| Small CNN | 87 % | 28 % |

- 40 jammed recordings, all sweep jammers from one laboratory; false alarms measured on 4 clean recordings from two receiver families.
- **Spoofing:** all visible satellites copied: found in 28 of 28 windows, within about 0.1 s of the start. **One to four false satellites added: never found**, because there is no second copy to see.

**On 22 unseen receivers, no method was good enough.** I set a goal in advance (at most 3 % false alarms on 80 % of receivers without any calibration) and missed it. The best statistics above stayed within 3 % on 1 of 22. Without calibration on the receiver itself, they should not be used.

![Unseen receivers](results/unseen.png)

## What I learned

- Simple statistics beat both trained models on real data, although the random forest won in simulation. The simulated receivers were too clean.
- Public data needs checking. Three "different" recordings were the same file, one readme gave the wrong sample format, and 4 of 10 "clean" receiver types contain steady tones.
- Rules fixed before testing make a failed idea easy to recognise.

## Limits

Tone, noise and pulse jammers are tested in simulation only. Outdoor performance is unknown: the outdoor set has no clean recordings. Attacks that take over smoothly are not tested.

## Repository

| Path | Content |
|---|---|
| `rfi/core.py` | statistics, spectrogram, CNN; knows nothing about GNSS |
| `rfi/gnss.py` | GPS codes, simulator, correlator |
| `rfi/detect.py` | all jamming detectors behind one interface |
| `rfi/selfwhite.py` | the calibration-free test for unseen receivers |
| `scripts/` | downloads, training, evaluation ([how to reproduce](docs/reproduce.md)) |
| `docs/` | [detailed results and data sources](docs/results.md), [rules fixed in advance](docs/evaluation_rules.md), [literature gaps](docs/literature_gaps.md) |

Run the checks with `pytest`.

## Licence and data

Code: MIT. The recordings in `samples/` are excerpts with their own licence, see [samples/README.md](samples/README.md). Other data is downloaded from its source and not included.
