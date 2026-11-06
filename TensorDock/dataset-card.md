---
dataset_info:
  features:
  - name: bw_image
    dtype: image
  - name: color_image
    dtype: image
  - name: title
    dtype: string
  - name: tags
    dtype: string
  splits:
  - name: train
    num_bytes: 21164802624.0
    num_examples: 11920
  download_size: 21164532246
  dataset_size: 21164802624.0
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---
