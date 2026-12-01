# Skip Predictor

Predicts whether a listener will skip a song or play it through.

Most recommenders match songs to a user's long-term taste. This project tests whether the user's recent behaviour adds signal on top of that. For example, if they skipped the last two upbeat songs, they probably won't want a third one right now.

## Approach

Each song play is classified as skip or no skip. The model gets four groups of inputs, each built only from information known before the song starts:

| Group | Examples |
|---|---|
| Song | energy, tempo, valence, popularity |
| Context | library, playlist or radio; shuffle; position in session |
| Long-term taste | distance from songs the user kept in past sessions, past skip rate |
| This session | last song skipped, skip streak, change from the last song, closeness to songs kept or skipped so far |

Logistic regression and LightGBM are trained four times, adding one group at a time, to measure how much each group helps.

## Data

Song features come from the public [Spotify Tracks dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (about 90k songs). It has no users or skips, so the notebook simulates listening sessions on top of the real songs.

For real listening data, download Spotify's [Music Streaming Sessions Dataset](https://www.aicrowd.com/challenges/spotify-sequential-skip-prediction-challenge) (needs an AIcrowd login) and put `log_mini.csv` and `tf_mini.csv` in `data/mssd/`. The notebook picks them up automatically.

## Results (simulated data)

| Inputs | ROC-AUC (LightGBM) |
|---|---|
| Song | 0.63 |
| + Context | 0.68 |
| + Long-term taste | 0.74 |
| + This session | 0.77 |

Session behaviour adds a clear gain over long-term taste, starting from the second song of a session. The simulation already assumes recent skips matter, so these numbers show that the method works. Real data is needed to measure the actual effect.

## Run

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab skip_prediction.ipynb
```

The song data downloads on first run if `data/spotify_tracks.csv` is missing.
