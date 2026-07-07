import os
import sys
import numpy as np
import csv
from pathlib import Path

# 添加脚本目录到 sys.path，以便导入 config.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 从 config.py 导入标签文件路径配置
from config import PATHS

sample_rate = 32000

# 使用从 config.py 导入的标签文件路径
labels_csv_path = PATHS["LABELS_CSV_PATH"]

# Download labels if not exist
if not os.path.isfile(labels_csv_path):
    print("Labels file not found, downloading...")
    os.makedirs(os.path.dirname(labels_csv_path), exist_ok=True)
    # 下载标签文件
    import urllib.request
    url = "https://github.com/qiuqiangkong/audioset_tagging_cnn/releases/download/v0.1/class_labels_indices.csv"
    urllib.request.urlretrieve(url, labels_csv_path)

# Load labels
with open(labels_csv_path, 'r') as f:
    reader = csv.reader(f, delimiter=',')
    lines = list(reader)

labels = []
ids = []
for i1 in range(1, len(lines)):
    ids.append(int(lines[i1][0]))
    labels.append(lines[i1][2])

labels_ids = dict(zip(labels, ids))

# Number of classes
classes_num = len(labels)
