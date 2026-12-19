# Mastering chain - what each step does and why

Target deliverable: podcast voice at **-16 LUFS integrated** (Apple Podcasts / Spotify
spoken-word norm), **true peak <= -1.5 dBTP**, **LRA <= 6**, speech-forward tonal
balance, no audible gating in pauses.

All DSP is ffmpeg (built-in filters), CPU, deterministic.

## Order

```
input wav (48 kHz mono f32)
  highpass=f=75                         remove rumble / mic thumps
  equalizer=f=320:t=q:w=1.1:g=-1.5      low-mid control ("mud" from small mics)
  equalizer=f=2500:t=q:w=1.4:g=1.0      intelligibility band
  equalizer=f=3300:t=q:w=1.0:g=+4       presence / "podcast" forwardness
  highshelf=f=9000:t=q:w=0.7:g=+3.5     air
  aexciter=amount=0.8:freq=7500         subtle harmonic sparkle above 7.5 kHz
  deesser=i=0.12:m=0.5:f=0.5:s=o        tame sibilant peaks only
  acompressor=threshold=-18dB:ratio=2:attack=10:release=200:knee=4:detection=rms
  volume=<static gain>                  solved from measurement
  amix pink noise @ -72 dBFS            "room tone" so pauses are not digital zero
  aresample=192000 + alimiter(-1.5dBTP, attack 1 ms, release 50 ms) + aresample=48000
  (then pcm_s24le wav, optional AAC 256k m4a, MP3 192k)
```

## Why two-pass static gain instead of `loudnorm`

`loudnorm` (single or two-pass with `linear=true`) silently falls back to *dynamic*
mode whenever the gain needed to reach -16 LUFS would push peaks past TP. Dynamic mode
re-gains the file in chunks - on speech that is audible pumping/breathing. Instead:

1. measure the chain output with `ebur128` (integrated LUFS, LRA, true peak);
2. apply a constant `volume = target - measured`;
3. limit at 4x oversampling to the TP ceiling;
4. measure again, correct gain (loop <= 5 iterations, tolerance 0.1 LU).

Result on the reference file: -16.0 LUFS, TP -1.5 dBTP, LRA 1.8, gain +5.6 dB.

## Why oversampled limiting

A sample-peak limiter at 48 kHz overshoots true peak by 1.5-2 dB on HF-rich speech
(measured: ceiling -2.1 dBFS -> TP -0.5 dBTP). Without oversampling the chain either
breaches TP or gives up ~2 dB of loudness. Limiting at 192 kHz then resampling down
lands TP exactly on the ceiling (-1.5 dBTP at ceiling -1.5 dBFS).

## Why the room tone

Inworld Voice Isolator writes near-digital silence in pauses (7.6 % of frames below
-80 dBFS on the reference file). With +6..10 dB of master gain that becomes a hard
"gate slam". A -72 dBFS pink-noise bed (`anoisesrc`, seed fixed for repeatability)
is inaudible on its own but keeps the noise floor continuous. Disable with
`--room-tone -99`.

## Tuning guide

| Symptom after processing | Adjustment |
|---|---|
| muffled / dull | raise `--presence 5-6`, `--air 4-5`, `--exciter 1.2-1.8` |
| harsh / sibilant | lower `--presence 2-3`, raise `--deess 0.18-0.25` (do not exceed 0.3) |
| boomy | add lowmid cut: `--preset podcast` default -1.5 dB at 320 Hz; callers can pass a custom chain |
| pumping / "breathing" | `--no-comp` or reduce ratio (the reference file already has LRA 1.8, compression adds little) |
| gated / chopped pauses | `--room-tone -66` (slightly higher bed) |
| too quiet in a loud podcast app | keep -16 LUFS; do NOT normalize to -14 for spoken word |
| stereo source | output is mono by design (model input is mono); acceptable for voice |

## Expected numbers (reference file, 17.8 s, 48 kHz stereo laptop-mic m4a)

| Stage | peak dBFS | rms dBFS | noise floor dBFS | presence 3-8k (re 1k) |
|---|---|---|---|---|
| input (mono) | -0.7 | -19.4 | -37.9 | -14.3 |
| isolated | -0.5 | -20.3 | -97.5* | -13.3 |
| mastered | -1.5 | -17.8 | -78.6 | -10.7 |

*not a real noise floor - the model gates pauses to digital silence.
