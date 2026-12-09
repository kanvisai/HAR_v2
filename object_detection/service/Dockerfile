# GPU service: HAR v3 and the HOI theft filter.
# Build from the repo root:
#   docker build -f object_detection/service/Dockerfile -t kanvis-harhoi:1.0.0 .
#
# HOI-DETR is not baked into the image. Mount the repo, the checkpoint and
# the codetr interpreter. See docs/KANVIS_HAND_GRPC_C3.md.

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    KANVIS_HAND_HOST=0.0.0.0 \
    KANVIS_HAND_PORT=50051 \
    HOI_DETR_DEVICE=cuda:0 \
    HOI_DETR_ROOT=/opt/HOI-DETR \
    HOI_DETR_CHECKPOINT=/opt/HOI-DETR/checkpoints/epoch_5.pth \
    HOI_DETR_PYTHON=/opt/hoi-python/bin/python

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf python3 /usr/bin/python

WORKDIR /opt/har_v2
COPY har /opt/har_v2/har
COPY har_frames /opt/har_v2/har_frames
COPY object_detection /opt/har_v2/object_detection

RUN python3 -m pip install --no-cache-dir \
        -r /opt/har_v2/object_detection/service/requirements.txt

ENV PYTHONPATH=/opt/har_v2/object_detection:/opt/har_v2/har:/opt/har_v2/har_frames
WORKDIR /opt/har_v2/object_detection

EXPOSE 50051
CMD ["python3", "-m", "service"]
