# Exact versions

## Models

| Model | Hugging Face revision | SHA-256 of the weights file |
|---|---|---|
| [FrontiersMind/NandiBERT-150M](https://huggingface.co/FrontiersMind/NandiBERT-150M) | `d5b5f366e3fd12279613bb5333b0ba37699743a3` | `0c4c92a8c4eaf0e6c6d279eb941a8d08ae44ac016b76e175a093dfe7fa48a8ac` |
| [FrontiersMind/NandiBERT-450M](https://huggingface.co/FrontiersMind/NandiBERT-450M) | `b446d067153f279bbf027d0164b30cbffeaa5447` | `13a0afbac656c08dc7835c6a5bcdd7b76b9bb9dbed174c77280649a652d117c7` |
| [google/muril-base-cased](https://huggingface.co/google/muril-base-cased) | `afd9f36c7923d54e97903922ff1b260d091d202f` | `e65e3b7aaa3ce16d23fc4218783efd0417880655f8f398e6cb1a111a0de0c95f` |

The two NandiBERT models trained on real news are different files (`model.pt`, not included here):

| Model | Parameters | File size | SHA-256 |
|---|---|---|---|
| 150M | 146,677,511 | 586,817,799 bytes | `ad95bfd74d518be91f0db2b5ceb6d56638aae17c69e09726564ffef18941fca4` |
| 450M | 445,718,535 | 1,782,981,895 bytes | `c0f79e2b67b26dcb2898ab2d8d15e63a3a47f8afb1c8c7e09e525ade27ec0a6d` |

## Software

| Package | Version |
|---|---|
| Python | 3.12.3 |
| torch | 2.13.0+cu130 (CUDA 13.0) |
| transformers | 5.6.2 |
| tokenizers | 0.22.2 |
| accelerate | 1.14.0 |
| safetensors | 0.8.0 |
| huggingface-hub | 1.16.1 |
| datasets | 5.0.0 |
| numpy | 2.4.6 |
| pandas | 2.3.3 |
| pyarrow | 24.0.0 |

GPUs: 2 x NVIDIA GeForce RTX 3060, 12 GB. The GPU model and driver (595.104.02) were read on 28 December 2026, after the runs. The logs record only the memory size.

## Data

Synthetic documents: [Sidharth1743/indicphi](https://huggingface.co/datasets/Sidharth1743/indicphi), revision `0eb5d2750673677634bb38e286271bdf752cfaff`.

Real news: [ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam), downloaded in September 2026. The revision wasn't recorded, so these are the file checksums (SHA-256).

```
55c24b2f0a2d11035919b34335db177344ce710f9f40ce352f90fb793f40e672  indicphi/train.jsonl
4ea0d15fa809512bd23d518f64c15d35034d9b3e731277da29500f38f0055f83  indicphi/eval.jsonl
cc3f8590d67a206aa50df8c5a6905072b0dea4a7eb97b2b7e81e73b78e30e1f0  data/naamapadam/as_test.parquet
60fe0694ea760402383cd2e19e5819a25716dcc5d9ffad844ff62de25460a3a6  data/naamapadam/as_train.parquet
b08cf8268bb4f8128edb98715b11dacea326ebd6c60efa2cf0f33da62b946a17  data/naamapadam/bn_test.parquet
33430cd5b152ecee4398d4f9f403d9409eae5f24fc8e8ee0c87526aa95ad4a7f  data/naamapadam/bn_train.parquet
d0c6655bb64e90009e578a1eb90423d70d30c2435a2ab5736b8c06d5b8fff9f3  data/naamapadam/gu_test.parquet
28dbf316e93e6095dd8f17cd0e95a3e55435db3969d75d78a23733c633420c9e  data/naamapadam/gu_train.parquet
ff5679ba5e589f2b8b02d00f493aa0f25dbee61ae8afd44918ff0e3ba0f15a2c  data/naamapadam/hi_test.parquet
bf6ee36029c291e0e868d84e6338c4a9c19eb2cb4f6000d74f584cb6557f2865  data/naamapadam/hi_train.parquet
f08e6bd6bba49336ee2ef0863891b49ebdf7bceaadff6f0d4963f6dd87de23aa  data/naamapadam/kn_test.parquet
85455ba85de633a723c7d8646f6e6c6880f73f34c015920290973986bdc6de10  data/naamapadam/kn_train.parquet
fc1a34518e403120d3b53e917ac738cdcc9d923efebe37ddb98dca18a1b4acf8  data/naamapadam/ml_test.parquet
80572742ed760eca3ef3ba5243ae8d0f05e01dd697c09ce612ec60bc66305ea2  data/naamapadam/ml_train.parquet
464b71d1f714bf90481d9e5f7e9f8c85d45d0d0bdeee9a6b3eb4f9aa0aa292cb  data/naamapadam/mr_test.parquet
1244d820cbecc5cf123b83c48b44f8369f9aa9cce7726c8addfcce9efd58fc12  data/naamapadam/mr_train.parquet
2430efdc4349777ee3cf2d1fa44a14cb23c53df7e658eface60dd16297cab7f0  data/naamapadam/or_test.parquet
755edce1d995e41f1d13e073ba5e062febbe1bdf62bc6a178f74da939b8a7465  data/naamapadam/or_train.parquet
6cffcc02af94395dfbbe95b11bc58a874b50024a97e8d3101c253c65f128a567  data/naamapadam/pa_test.parquet
2593718326427f94c0ef0e1642e124599fa170e2745591d0009c49285edb478b  data/naamapadam/pa_train.parquet
c079a0e26a0a618f9fde87aae5bc9024782046ef11c519e2fd437327d682bbf7  data/naamapadam/ta_test.parquet
9443a9a654c803ea9d8aee48bae0d935da64fa77c2b93199c7a41f6fcd7ad580  data/naamapadam/ta_train.parquet
2b7f735b77ed46bd0a36d397c1ba2038b681a34101d3c49015e19da567acc359  data/naamapadam/te_test.parquet
71fe53cc3a48f71147b1d27cd391ff38fd390001ceb40c089c977a96cb98c664  data/naamapadam/te_train.parquet
```
