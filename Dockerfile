# LGMCTS (IROS 2024) - headless CPU replication image (OSRR).
# Build:  docker build -t osrr/changhaonan__lgmcts-d:demo .
# Demo:   docker run --rm --init --network none --cpus=2 --memory=6g osrr/changhaonan__lgmcts-d:demo
# Figure and table:  add  -e OUT_DIR=/out -v <writable dir>:/out
# No GPU, display or API key is used: goals come from the scene files, not from GPT.
FROM python:3.9-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgl1 libglib2.0-0 libgomp1 libegl1 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.1.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.11.4 pybullet==3.2.6 h5py==3.10.0 \
        Pillow==10.2.0 einops==0.7.0 tqdm==4.66.1 importlib-resources==6.1.1 \
        opencv-python-headless==4.9.0.80 open3d-cpu==0.18.0 gym==0.26.2 anytree==2.12.1 \
        omegaconf==2.3.0 dm-tree==0.1.8 kornia==0.7.1 shapely==2.0.2 transforms3d==0.4.1 \
        openai==0.28.0 natsort==8.4.0 matplotlib==3.8.2

WORKDIR /opt/lgmcts
COPY . /opt/lgmcts
RUN pip install --no-cache-dir --no-deps -e . \
    && useradd -m -u 1001 runner
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=2
USER runner
CMD ["python", "docker/demo.py"]
