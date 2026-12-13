# Industrial acoustic anomaly detection

**Arslan Kenbayev · KAIST · March–June 2025**  
Team project using Python and the DCASE 2020 Task 2 autoencoder baseline

Can a model trained on the sound of a working valve flag a possible fault it has never heard? In this project, we used recordings of normal machine operation to learn which sounds an autoencoder could reconstruct reliably.

## My contribution

I implemented an unsupervised machine condition monitoring pipeline using the DCASE 2020 baseline and the ToyADMOS and MIMII datasets. I trained autoencoders on industrial valve recordings and used reconstruction error to distinguish normal operation from anomalous behavior.

## How the detector scores a recording

1. **Represent the sound.** The baseline converts short windows of audio into log-mel spectral features. Each feature vector captures how energy is distributed across frequency bands over time.
2. **Learn normal operation.** The encoder compresses the features and the decoder reconstructs them. Training on normal recordings minimizes the difference between the input and its reconstruction.
3. **Score a new recording.** For each window, the model averages the squared reconstruction error across features. The highest window error becomes the recording score. This makes the detector sensitive to brief changes, including short bursts of background noise.

## Shared PyTorch implementation

[baseline.py](baseline.py) contains the autoencoder, training loop, anomaly score and ROC evaluation functions extracted from the EE488C team baseline notebook contributed by aimabai and shared with permission. The source notebook defaults to fan recordings. These functions accept precomputed features for different machine types, including valves.

Install the dependencies with python -m pip install torch scikit-learn tqdm. Run python demo.py for a CPU smoke test with synthetic features. The demo checks the training and scoring pipeline without measuring performance on real audio.

## Project context and resources

This page describes my contribution to a team project. The team notebooks and trained weights remain private. The links below point to the original challenge materials.

- [DCASE 2020 Task 2 — task definition, datasets and evaluation](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds)
- [Official autoencoder baseline](https://github.com/y-kawagu/dcase2020_task2_baseline)
