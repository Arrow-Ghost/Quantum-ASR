# Quantum ASR

**Live Hindi–English speech translation with a hybrid variational language identifier.**

Speech is detected as Hindi or English by a hybrid quantum–classical model (a 10-qubit variational circuit, simulated by a custom CUDA / C++ statevector engine with adjoint gradients), then transcribed and translated by AI4Bharat and Whisper models, and delivered to a whole audience: phones over Wi-Fi and ESP32 caption receivers over ESP-NOW radio.

```
mic -> Silero VAD -> [Whisper-base embedding -> 10-qubit circuit] -> hi | en
        hi -> IndicConformer (AI4Bharat) -> IndicTrans2 hi->en  \
        en -> distil-Whisper             -> IndicTrans2 en->hi  -> phones (WebSocket) + ESP32 receivers (ESP-NOW) + speaker
```

| Document | For |
|---|---|
| [INSTRUCTIONS.md](INSTRUCTIONS.md) | running everything on the GPU laptop |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | central device, gateway, receivers, phones: hardware, protocols, latency, scaling |
| [docs/TECHNICAL_DESIGN.md](docs/TECHNICAL_DESIGN.md) | models, quantum engine, data and training design |
| [firmware/README.md](firmware/README.md) | flashing the ESP32 gateway and receivers |

Quick reference:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1   # once
.\train.ps1                                            # data -> train -> evaluate -> benchmark
.\live.ps1 --broadcast --gateway COM5                  # live translation to phones + radio receivers
.\.venv\Scripts\python -m qasr research --seeds 5      # baselines, statistics, learning curves, noise
.\.venv\Scripts\python -m qasr simbench                # our kernels vs PennyLane vs PyTorch
```

To check the training path on any CPU machine without downloading anything:

```powershell
python -m qasr smoketest
```
