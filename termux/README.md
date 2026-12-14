# agogoTTS for Termux

Offline Chichewa TTS using the INT8 VITS model and acoustic G2P model from the agogoTTS v1.0 release.

## Command

```bash
Agogo "Moni, muli bwanji?"
```

The executable name is `Agogo`. All arguments after it are speech text, so this also speaks the first word when it is literally "Agogo":

```bash
Agogo "Agogo, moni!"
```

Output defaults to `chichewa_offline.wav` in the current directory. Choose another path with:

```bash
Agogo -o greeting.wav "Moni, muli bwanji?"
```

## Dependencies

The package depends on Termux packages `python`, `python-numpy`, and `python-onnxruntime`. Model assets are downloaded from the public agogoTTS v1.0 GitHub release and checksum-verified during the package build.

## Status

The package build workflow creates an architecture-independent .deb. It still needs a published, signed Termux APT repository before users can install it with `pkg install agogotts`. Do not use an installation command from an unpublished repository.
