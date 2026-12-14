# agogoTTS for Termux

Offline Chichewa TTS using the INT8 VITS model and acoustic G2P model from the agogoTTS v1.0 release. Speech is played directly through the device audio output using SoX.

## Speak

```bash
Agogo "Moni, muli bwanji?"
```

The command synthesizes speech and plays it immediately. It does not create a WAV file by default.

The executable name is `Agogo`. The word is ordinary speech text, not a special command prefix:

```bash
Agogo "Agogo, moni!"
```

## Save a WAV while speaking

```bash
Agogo -o greeting.wav "Moni, muli bwanji?"
```

## Save without playing

```bash
Agogo --no-play -o greeting.wav "Moni, muli bwanji?"
```

WAV files are mono, 22050 Hz, 16-bit PCM.

## Dependencies

The installer installs Termux packages `python`, `python-numpy`, `python-onnxruntime`, and `sox`. SoX's `play` command receives generated PCM audio through standard input; no temporary audio file is needed for playback.

Model assets are downloaded from the public agogoTTS v1.0 GitHub release and checksum-verified during the package build.
