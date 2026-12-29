# recsys-pytorch

Recommender system models in PyTorch, trained and compared on public datasets. The first part covers ranking: logistic regression, Factorization Machine (FM) and DeepFM, on the 40 million rows of Avazu.

Companion repo to [RustRetrieve](https://github.com/gwenmabon/rustretrieve), a real-time retrieval and ranking engine in Rust. RustRetrieve handles candidate retrieval and serving; this repo trains the ranking models.

## Ranking results (Avazu)

Trained on 8 days, validated on the 9th, tested on the 10th. Mean ± standard deviation over 3 seeds.

| Model | AUC | Log loss | Calibration error | Params | Train time |
|---|---|---|---|---|---|
| Logistic regression | 0.7379 ± 0.0003 | 0.4025 ± 0.0003 | 0.0170 ± 0.0016 | 0.5 M | 31 s |
| FM | 0.7420 ± 0.0014 | 0.4016 ± 0.0001 | 0.0215 ± 0.0034 | 4.6 M | 93 s |
| Deep only (MLP on embeddings) | 0.7436 ± 0.0006 | 0.3998 ± 0.0002 | 0.0170 ± 0.0024 | 4.1 M | 101 s |
| **DeepFM** | **0.7455 ± 0.0013** | **0.3987 ± 0.0008** | **0.0159 ± 0.0018** | 4.6 M | 137 s |

Train time is on the GPU of a MacBook with an M2 Pro.

**Takeaway:** DeepFM adds 0.008 AUC over logistic regression, for about 4 times the training time. It beats FM and the deep part alone on each of the 3 seeds, but only by 0.004 and 0.002.

<img src="docs/calibration.png" alt="Calibration curves" width="450">

All the models predict slightly too many clicks on the test day.

### Ablations

Each row changes one thing in the DeepFM (embedding size 8, layers 64-32, shared embeddings).

| Variant | AUC | Log loss | Params | Train time |
|---|---|---|---|---|
| DeepFM | 0.7455 ± 0.0013 | 0.3987 ± 0.0008 | 4.6 M | 137 s |
| Embedding size 4 | 0.7431 ± 0.0008 | 0.3996 ± 0.0002 | 2.6 M | 110 s |
| Embedding size 16 | 0.7457 ± 0.0008 | 0.3985 ± 0.0004 | 8.7 M | 202 s |
| Separate embeddings | 0.7454 ± 0.0011 | 0.3989 ± 0.0008 | 8.7 M | 169 s |
| 1 layer (64) | 0.7444 ± 0.0015 | 0.3990 ± 0.0008 | 4.6 M | 128 s |
| 3 layers (64-32-16) | 0.7445 ± 0.0023 | 0.3996 ± 0.0013 | 4.6 M | 154 s |

Sharing the embeddings halves the number of parameters at no cost in AUC. Size 4 is too small, and size 16 brings nothing measurable. The number of layers makes no clear difference.

## Models

- **Logistic regression**: a bias and one weight for each field value.
- **FM** (Rendle, 2010): adds the interactions between all pairs of fields, computed with the sum-square trick in O(nk) instead of O(n²k).
- **DeepFM** (Guo et al., 2017): the FM logit plus the output of an MLP, both on the same embedding table.

Settings: AdamW, learning rate 0.001, no weight decay, batch size 4096, dropout 0.1, early stopping on the validation loss.

## Data

[Avazu](https://www.kaggle.com/c/avazu-ctr-prediction): 10 days of mobile ad impressions, 22 categorical fields, 17% clicks.

- **Split by day**, so that the models are tested on the future. Scores are not comparable with papers that split Avazu at random.
- **Vocabulary from the training days only.** Values seen fewer than 10 times go to an "other" value for each field, which leaves 511,730 values.

## Reproduce

```bash
uv sync
curl -L -o data/Avazu_x4.zip https://huggingface.co/datasets/reczoo/Avazu_x4/resolve/main/Avazu_x4.zip
uv run python scripts/prepare_avazu.py
uv run python scripts/compare_models.py               # results table, about 20 minutes
uv run python scripts/compare_models.py --ablations   # about 40 minutes
uv run python scripts/plot_calibration.py
```

For a quick try, `prepare_avazu.py --n-rows 2000000` then `compare_models.py --data avazu_sample --seeds 1` trains all the models in about 30 seconds.

`make_synthetic.py` and `train_synthetic.py` run the DeepFM on synthetic data with known pair interactions, without any download.

## ONNX export

```bash
uv run python scripts/export_deepfm.py
```

Exports the DeepFM trained by `compare_models.py` to `data/deepfm.onnx`, for any batch size. The script then compares ONNX Runtime with PyTorch on rows of the test day, for batch sizes 1, 2 and 1000, and fails if a logit differs by more than 1e-5. The largest difference measured is 1e-6.

## Limitations

- One dataset and one test day, with no online test.
- All the models use the same settings, with no tuning for each model.
- 3 seeds only: differences of about 0.001 AUC are within the noise.
- Many values of the test day are new: 63% of the IP addresses fall into "other". The FM and deep models overfit after one epoch.
- Runs with the same seed differ slightly on Apple GPUs.

## Next

- Serving the ONNX model from RustRetrieve, with latency numbers.
- Sequence model (SASRec) on the user history.

## References

- S. Rendle. Factorization Machines. ICDM 2010.
- H. Guo et al. DeepFM: A Factorization-Machine based Neural Network for CTR Prediction. IJCAI 2017.
