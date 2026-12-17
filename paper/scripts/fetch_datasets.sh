#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-./datasets}"
mkdir -p "$OUT_DIR"

echo "Downloading AG News (Zhang et al., 2015)..."
curl -fsSL "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv" \
  -o "$OUT_DIR/ag_news_train.csv"
curl -fsSL "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv" \
  -o "$OUT_DIR/ag_news_test.csv"

echo "Downloading SST-5 (Socher et al., 2013)..."
curl -fsSL "https://huggingface.co/datasets/SetFit/sst5/resolve/main/train.jsonl" \
  -o "$OUT_DIR/sst5_train.jsonl"
curl -fsSL "https://huggingface.co/datasets/SetFit/sst5/resolve/main/dev.jsonl" \
  -o "$OUT_DIR/sst5_val.jsonl"
curl -fsSL "https://huggingface.co/datasets/SetFit/sst5/resolve/main/test.jsonl" \
  -o "$OUT_DIR/sst5_test.jsonl"

echo "Downloading HTTP Dataset CSIC 2010 (Gimenez et al., 2010)..."
curl -fsSL "https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/normalTrafficTraining.txt" \
  -o "$OUT_DIR/csic_normal_train.txt"
curl -fsSL "https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/normalTrafficTest.txt" \
  -o "$OUT_DIR/csic_normal_test.txt"
curl -fsSL "https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/anomalousTrafficTest.txt" \
  -o "$OUT_DIR/csic_anomalous_test.txt"

echo "All datasets fetched into $OUT_DIR."
ls -lh "$OUT_DIR"
