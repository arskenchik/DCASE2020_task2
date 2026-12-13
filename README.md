# Industrial acoustic anomaly detection

**Arslan Kenbayev · KAIST · March–June 2025**  
Team project using Python and the DCASE 2020 Task 2 autoencoder baseline

Can a model trained on the sound of a working valve flag a possible fault it has never heard? In this project, we used recordings of normal machine operation to learn which sounds an autoencoder could reconstruct reliably.

## My contribution

I implemented an unsupervised machine condition monitoring pipeline using the DCASE 2020 baseline and the ToyADMOS and MIMII datasets. I trained autoencoders on industrial valve recordings and used reconstruction error to distinguish normal operation from anomalous behavior.

## How the detector scores a recording

1. **Represent the sound.** The baseline converts short windows of audio into log-mel spectral features. Each feature vector captures how energy is distributed across frequency bands over time.
2. **Learn normal operation.** The encoder compresses the features and the decoder reconstructs them. Training on normal recordings minimizes the difference between the input and its reconstruction.
3. **Score a new recording.** The baseline averages squared reconstruction errors across features and time windows. A larger score flags a recording for closer inspection.

For a valve, an unusual sound may occur during only one part of its operating cycle. Averaging over the whole clip can dilute that brief increase in error. One follow-up experiment would compare the mean score with the highest-scoring windows at the same false-alarm rate.

## Project context and resources

This page describes my contribution to a team project. The team notebooks and trained weights remain private. The links below point to the original challenge materials.

- [DCASE 2020 Task 2 — task definition, datasets and evaluation](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds)
- [Official autoencoder baseline](https://github.com/y-kawagu/dcase2020_task2_baseline)
