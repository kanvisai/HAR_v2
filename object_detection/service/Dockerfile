# GPU service: HAR v3 + HOI theft filter. HOI-DETR + Miniforge se preparan en el entrypoint.
# Build desde la raíz del repo:
#   docker build -f object_detection/service/Dockerfile -t kanvis-harhoi:1.0.0 .

# Debe coincidir con torch cu128; nvcc necesario para compilar mmcv.
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    KANVIS_HAND_HOST=0.0.0.0 \
    KANVIS_HAND_PORT=50051 \
    KANVIS_HARHOI_PERSIST=/opt/kanvis-harhoi-persist \
    HOI_DETR_ROOT=/opt/kanvis-harhoi-persist/HOI-DETR \
    HOI_DETR_CHECKPOINT=/opt/kanvis-harhoi-persist/HOI-DETR/checkpoints/epoch_5.pth \
    MINIFORGE_ROOT=/opt/kanvis-harhoi-persist/miniforge3 \
    HOI_DETR_PYTHON=/opt/kanvis-harhoi-persist/miniforge3/envs/codetr/bin/python \
    HOI_DETR_DEVICE=cuda:0 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    TORCH_CUDA_ARCH_LIST=12.0+PTX \
    MMCV_MAX_JOBS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-tk \
        python3-pip \
        git \
        curl \
        wget \
        aria2 \
        ca-certificates \
        build-essential \
        ninja-build \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf python3 /usr/bin/python

WORKDIR /opt/har_v2
COPY har /opt/har_v2/har
COPY har_frames /opt/har_v2/har_frames
COPY object_detection /opt/har_v2/object_detection

RUN python3 -m pip install --no-cache-dir \
        -r /opt/har_v2/object_detection/service/requirements.txt \
    && chmod +x /opt/har_v2/object_detection/service/entrypoint.sh \
        /opt/har_v2/object_detection/service/ensure_hoi_stack.sh \
        /opt/har_v2/object_detection/service/verify_ready.sh \
        /opt/har_v2/object_detection/service/install_mmcv_codetr.sh

ENV PYTHONPATH=/opt/har_v2/object_detection:/opt/har_v2/har:/opt/har_v2/har_frames
WORKDIR /opt/har_v2/object_detection

EXPOSE 50051
ENTRYPOINT ["/opt/har_v2/object_detection/service/entrypoint.sh"]
CMD ["python3", "-m", "service"]