# agogoTTS for Termux

Offline Chichewa text-to-speech using the INT8 VITS voice model and acoustic G2P model. Speech plays directly through the device audio output using SoX.

## Install

Download the setup script and run it in Termux:

```bash
curl -fLO https://raw.githubusercontent.com/ugartworkscomp-svg/agogo-tts/main/agogo-setup.sh
bash agogo-setup.sh
```

The setup script checks the device architecture, installs the required Termux packages, downloads the voice and pronunciation models, verifies their checksums, and installs the latest agogoTTS engine.

## Speak

```bash
Agogo "Moni, muli bwanji?"
```

Speech is generated and played immediately. No WAV file is created by default.

## Save a WAV while speaking

```bash
Agogo -o greeting.wav "Moni, muli bwanji?"
```

## Save without playing

```bash
Agogo --no-play -o greeting.wav "Moni, muli bwanji?"
```

WAV files are mono, 22050 Hz, 16-bit PCM.

## Update the engine

To update the installed Python engine without downloading the models again:

```bash
curl -fL https://raw.githubusercontent.com/ugartworkscomp-svg/agogo-tts/main/termux/agogotts.py -o "$PREFIX/lib/agogotts/agogotts.py"
```

